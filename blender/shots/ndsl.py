from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import math
from typing import Protocol, TypeGuard, final

from common import bl
from common.bl import Setting, driver, setup

import bpy

type Num = float | X
type Arg = float | X | Sequence[float]
type Input = Arg | str | bpy.types.NodeSocket | None
type Inputs = Mapping[int | str, Input] | Mapping[int, Input] | Mapping[str, Input]

class Finish(Protocol):
    def __call__(self, sh: X, volume: bool = False, disp: X | None = None) -> bpy.types.Material: ...

def _plain(a: Arg) -> TypeGuard[Num]:
    """Tell a single number from a vector or a colour."""
    return not a.v if isinstance(a, X) else isinstance(a, (int, float))

def _tinted(a: Arg) -> bool:
    if isinstance(a, X):
        return a.s.type == "RGBA"
    return not isinstance(a, (int, float)) and len(a) == 4

def _fitted(kind: str, v: float | str | Sequence[float]) -> Setting:
    """Bring a value into the form that a socket of this kind takes."""
    if isinstance(v, str):
        return v
    if isinstance(v, (int, float)):
        if kind in ("VECTOR", "RGBA"):
            return (v,) * (4 if kind == "RGBA" else 3)
    elif kind == "RGBA" and len(v) == 3:
        return (*v, 1.0)
    if not isinstance(v, Sequence):
        if kind == "INT":
            return int(v)
        if kind == "BOOLEAN":
            return bool(v)
    return v

@final
class X:
    __slots__ = ("g", "s")

    def __init__(self, g: G, s: bpy.types.NodeSocket) -> None:
        self.g: G = g
        self.s: bpy.types.NodeSocket = s

    @property
    def v(self) -> bool:
        return self.s.type in ("VECTOR", "RGBA")

    def __add__(self, b: Arg) -> X:
        return self.g.bi("ADD", self, b)

    def __radd__(self, b: float | Sequence[float]) -> X:
        return self.g.bi("ADD", b, self)

    def __sub__(self, b: Arg) -> X:
        return self.g.bi("SUBTRACT", self, b)

    def __rsub__(self, b: float | Sequence[float]) -> X:
        return self.g.bi("SUBTRACT", b, self)

    def __mul__(self, b: Arg) -> X:
        return self.g.bi("MULTIPLY", self, b)

    def __rmul__(self, b: float | Sequence[float]) -> X:
        return self.g.bi("MULTIPLY", b, self)

    def __truediv__(self, b: Arg) -> X:
        return self.g.bi("DIVIDE", self, b)

    def __rtruediv__(self, b: float | Sequence[float]) -> X:
        return self.g.bi("DIVIDE", b, self)

    def __pow__(self, b: Num) -> X:
        return self.g.m("POWER", self, b)

    def __mod__(self, b: Num) -> X:
        return self.g.m("FLOORED_MODULO", self, b)

    def __neg__(self) -> X:
        return self * -1.0

    def __gt__(self, b: Num) -> X:
        return self.g.m("GREATER_THAN", self, b)

    def __lt__(self, b: Num) -> X:
        return self.g.m("LESS_THAN", self, b)

    @property
    def x(self) -> X:
        return self.g.sep(self)[0]

    @property
    def y(self) -> X:
        return self.g.sep(self)[1]

    @property
    def z(self) -> X:
        return self.g.sep(self)[2]

@final
class G:
    def __init__(self, nt: bpy.types.NodeTree) -> None:
        self.nt: bpy.types.NodeTree = nt
        self.link: Callable[[bpy.types.NodeSocket, bpy.types.NodeSocket], bpy.types.NodeLink | None] = nt.links.new
        # values and places that several formulas of one tree share, by name
        self.known: dict[str, X] = {}
        self.places: dict[str, tuple[X, X, X]] = {}
        self._sep: dict[int, list[X]] = {}
        self._nodes: dict[str, bpy.types.Node] = {}
        self._images: dict[tuple[str, int | None, str, str], bpy.types.Node] = {}

    # ---- plumbing
    def node(self, t: str, **kw: Setting) -> bpy.types.Node:
        return setup(self.nt.nodes.new(t), **kw)

    def put(self, sock: bpy.types.NodeSocket, v: Input) -> None:
        if v is None:
            return
        if isinstance(v, X):
            _ = self.link(v.s, sock)
        elif isinstance(v, bpy.types.NodeSocket):
            _ = self.link(v, sock)
        else:
            bl.put(sock, _fitted(sock.type, v))

    def call(self, t: str, ins: Inputs | None = None, out: int | str = 0, **kw: Setting) -> X:
        """node of type t; ins: {index or name: value}; returns X of output `out` (index or name)"""
        n = self.node(t, **kw)
        for k, v in (ins or {}).items():
            self.put(n.inputs[k], v)
        return X(self, n.outputs[out])

    def _once(self, t: str) -> bpy.types.Node:
        """Return the only node of this type, for nodes without inputs."""
        if t not in self._nodes:
            self._nodes[t] = self.node(t)
        return self._nodes[t]

    # ---- scalar / vector maths
    def m(self, op: str, *a: Num, clamp: bool = False) -> X:
        n = self.node("ShaderNodeMath", operation=op, use_clamp=clamp)
        for i, x in enumerate(a):
            self.put(n.inputs[i], x)
        return X(self, n.outputs[0])

    def vm(self, op: str, *a: Arg, out: int = 0) -> X:
        n = self.node("ShaderNodeVectorMath", operation=op)
        for i, x in enumerate(a):
            self.put(n.inputs[i], x)
        return X(self, n.outputs[out])

    def bi(self, op: str, a: Arg, b: Arg) -> X:
        if _plain(a):
            if _plain(b):
                return self.m(op, a, b)
            if op == "MULTIPLY":
                return self.scale(b, a)
        elif _plain(b):
            if op == "MULTIPLY":
                return self.scale(a, b)
            if op == "DIVIDE":
                return self.scale(a, 1.0 / b if isinstance(b, (int, float)) else self.m("DIVIDE", 1.0, b))
        return self.vm(op, a, b)

    def scale(self, v: Arg, k: Num) -> X:
        n = self.node("ShaderNodeVectorMath", operation="SCALE")
        self.put(n.inputs[0], v)
        self.put(n.inputs["Scale"], k)
        return X(self, n.outputs[0])

    def sin(self, a: Num) -> X:
        return self.m("SINE", a)

    def cos(self, a: Num) -> X:
        return self.m("COSINE", a)

    def tan(self, a: Num) -> X:
        return self.m("TANGENT", a)

    def asin(self, a: Num) -> X:
        return self.m("ARCSINE", a)

    def acos(self, a: Num) -> X:
        return self.m("ARCCOSINE", a)

    def atan(self, a: Num) -> X:
        return self.m("ARCTANGENT", a)

    def sqrt(self, a: Num) -> X:
        return self.m("SQRT", a)

    def abs(self, a: Num) -> X:
        return self.m("ABSOLUTE", a)

    def floor(self, a: Num) -> X:
        return self.m("FLOOR", a)

    def ceil(self, a: Num) -> X:
        return self.m("CEIL", a)

    def fract(self, a: Num) -> X:
        return self.m("FRACT", a)

    def exp(self, a: Num) -> X:
        return self.m("EXPONENT", a)

    def sign(self, a: Num) -> X:
        return self.m("SIGN", a)

    def round(self, a: Num) -> X:
        return self.m("ROUND", a)

    def tanh(self, a: Num) -> X:
        return self.m("TANH", a)

    def atan2(self, y: Num, x: Num) -> X:
        return self.m("ARCTAN2", y, x)

    def pow(self, a: Num, b: Num) -> X:
        return self.m("POWER", a, b)

    def log(self, a: Num, b: Num = math.e) -> X:
        return self.m("LOGARITHM", a, b)

    def _fold(self, op: str, a: Arg, b: Arg) -> X:
        return self.m(op, a, b) if _plain(a) and _plain(b) else self.vm(op, a, b)

    def min(self, a: Arg, b: Arg, *r: Arg) -> X:
        e = self._fold("MINIMUM", a, b)
        return self.min(e, *r) if r else e

    def max(self, a: Arg, b: Arg, *r: Arg) -> X:
        e = self._fold("MAXIMUM", a, b)
        return self.max(e, *r) if r else e

    def clamp(self, a: Arg, lo: Arg = 0.0, hi: Arg = 1.0) -> X:
        return self.min(self.max(a, lo), hi)

    def sat(self, a: Num) -> X:
        return self.m("ADD", a, 0.0, clamp=True)

    def dot(self, a: Arg, b: Arg) -> X:
        return self.vm("DOT_PRODUCT", a, b, out=1)

    def len(self, a: Arg) -> X:
        return self.vm("LENGTH", a, out=1)

    def dist(self, a: Arg, b: Arg) -> X:
        return self.vm("DISTANCE", a, b, out=1)

    def norm(self, a: Arg) -> X:
        return self.vm("NORMALIZE", a)

    def cross(self, a: Arg, b: Arg) -> X:
        return self.vm("CROSS_PRODUCT", a, b)

    def reflect(self, i: Arg, n: Arg) -> X:
        return self.vm("REFLECT", i, n)

    def xyz(self, x: Num = 0.0, y: Num = 0.0, z: Num = 0.0) -> X:
        return self.call("ShaderNodeCombineXYZ", {0: x, 1: y, 2: z})

    def sep(self, v: X) -> list[X]:
        k = v.s.as_pointer()
        if k not in self._sep:
            n = self.node("ShaderNodeSeparateXYZ")
            self.put(n.inputs[0], v)
            self._sep[k] = [X(self, o) for o in n.outputs]
        return self._sep[k]

    def val(self, v: float, label: str = "") -> X:
        n = self.node("ShaderNodeValue")
        bl.put(n.outputs[0], float(v))
        n.label = label
        return X(self, n.outputs[0])

    def rot2(self, x: Num, y: Num, a: Num) -> tuple[X, X]:
        c, s = self.cos(a), self.sin(a)
        return x * c - y * s, x * s + y * c

    # ---- shaping
    def step(self, a: Num, b: Num, x: Num, to: tuple[Num, Num] = (0.0, 1.0), kind: str = "SMOOTHSTEP") -> X:
        """smoothstep from a to b (a>b allowed)"""
        n = self.node("ShaderNodeMapRange", interpolation_type=kind)
        if isinstance(a, (int, float)) and isinstance(b, (int, float)) and a > b:
            a, b, to = b, a, (to[1], to[0])
        for i, v in enumerate((x, a, b, to[0], to[1])):
            self.put(n.inputs[i], v)
        return X(self, n.outputs[0])

    def line(self, a: Num, b: Num, x: Num, to: tuple[Num, Num] = (0.0, 1.0)) -> X:
        return self.step(a, b, x, to, "LINEAR")

    def mix(self, a: Arg, b: Arg, f: Num, kind: str | None = None) -> X:
        t = kind or ("RGBA" if _tinted(a) or _tinted(b) else "FLOAT" if _plain(a) and _plain(b) else "VECTOR")
        n = self.node("ShaderNodeMix", data_type=t)
        i, o = {"FLOAT": (2, 0), "VECTOR": (4, 1), "RGBA": (6, 2)}[t]
        self.put(n.inputs[0], f)
        self.put(n.inputs[i], a)
        self.put(n.inputs[i + 1], b)
        return X(self, n.outputs[o])

    def blend(self, op: str, a: Arg, b: Arg, f: Num = 1.0) -> X:
        n = self.node("ShaderNodeMix", data_type="RGBA", blend_type=op)
        self.put(n.inputs[0], f)
        self.put(n.inputs[6], a)
        self.put(n.inputs[7], b)
        return X(self, n.outputs[2])

    def ramp(self, x: Num, stops: Sequence[tuple[float, Sequence[float]]], interp: str = "LINEAR") -> X:
        """stops [(pos,(r,g,b[,a])),...]"""
        n = self.node("ShaderNodeValToRGB")
        if (r := bl.exact(n, bpy.types.ShaderNodeValToRGB).color_ramp) is None:
            raise ValueError("a colour ramp without colours")
        _ = setup(r, interpolation=interp)
        self.put(n.inputs[0], x)
        while len(r.elements) < len(stops):
            _ = r.elements.new(1.0)
        for e, (p, c) in zip(r.elements, sorted(stops, key=lambda q: q[0])):
            e.position = p
            e.color = (*c, 1.0) if len(c) == 3 else c
        return X(self, n.outputs[0])

    def curve(self, x: Num, pts: Sequence[tuple[float, float]]) -> X:
        n = self.node("ShaderNodeFloatCurve")
        if (m := bl.exact(n, bpy.types.ShaderNodeFloatCurve).mapping) is None:
            raise ValueError("a curve without points")
        c = m.curves[0]
        self.put(n.inputs[1], x)
        for i, (a, b) in enumerate(pts):
            if i < 2:
                p = c.points[i]
                p.location = (a, b)
            else:
                _ = c.points.new(a, b)
        m.update()
        return X(self, n.outputs[0])

    # ---- noise
    def noise(
        self,
        p: Arg,
        scale: Num = 1.0,
        detail: Num = 2.0,
        rough: Num = 0.5,
        lac: Num = 2.0,
        w: Num | None = None,
        kind: str = "FBM",
        dist: Num = 0.0,
        dims: str | None = None,
        out: int | str = 0,
        offset: Num | None = None,
        gain: Num | None = None,
        normalize: bool = True,
    ) -> X:
        d = dims or ("4D" if w is not None else "3D")
        n = self.node("ShaderNodeTexNoise", noise_dimensions=d, noise_type=kind, normalize=normalize)
        s = n.inputs
        if d != "1D":
            self.put(s["Vector"], p)
        if d in ("1D", "4D"):
            self.put(s["W"], p if d == "1D" else w)
        for k, v in (
            ("Scale", scale),
            ("Detail", detail),
            ("Roughness", rough),
            ("Lacunarity", lac),
            ("Distortion", dist),
            ("Offset", offset),
            ("Gain", gain),
        ):
            if v is not None and k in s:
                self.put(s[k], v)
        return X(self, n.outputs[out])

    def voronoi(
        self,
        p: Arg,
        scale: Num = 1.0,
        rand: Num = 1.0,
        feature: str = "F1",
        dims: str = "3D",
        w: Num | None = None,
        smooth: Num | None = None,
        out: str = "Distance",
        detail: Num = 0.0,
        metric: str = "EUCLIDEAN",
    ) -> X:
        n = self.node("ShaderNodeTexVoronoi", voronoi_dimensions=dims, feature=feature)
        if feature not in ("DISTANCE_TO_EDGE", "N_SPHERE_RADIUS"):
            _ = setup(n, distance=metric)
        s = n.inputs
        if dims != "1D":
            self.put(s["Vector"], p)
        if dims in ("1D", "4D"):
            self.put(s["W"], p if dims == "1D" else w)
        self.put(s["Scale"], scale)
        self.put(s["Randomness"], rand)
        if "Detail" in s:
            self.put(s["Detail"], detail)
        if smooth is not None and "Smoothness" in s:
            self.put(s["Smoothness"], smooth)
        return X(self, n.outputs[out])

    def white(self, p: Arg, dims: str = "3D", w: Num | None = None, out: int | str = 0) -> X:
        n = self.node("ShaderNodeTexWhiteNoise", noise_dimensions=dims)
        if dims != "1D":
            self.put(n.inputs["Vector"], p)
        if dims in ("1D", "4D"):
            self.put(n.inputs["W"], p if dims == "1D" else w)
        return X(self, n.outputs[out])

    # ---- shader side
    def frame(self) -> X:
        """film frame as a float (shader: driver, geometry: scene time)"""
        if "frame" not in self.known:
            if self.nt.bl_idname == "GeometryNodeTree":
                self.known["frame"] = self.call("GeometryNodeInputSceneTime", out="Frame")
            else:
                x = self.val(0, "frame")
                driver(x.s, "default_value").expression = "frame"
                self.known["frame"] = x
        return self.known["frame"]

    def attr(self, name: str, out: int | str = "Fac", kind: str = "GEOMETRY") -> X:
        return self.call("ShaderNodeAttribute", out=out, attribute_name=name, attribute_type=kind)

    def geo(self, out: str = "Position") -> X:
        return X(self, self._once("ShaderNodeNewGeometry").outputs[out])

    def path(self, out: str = "Is Camera Ray") -> X:
        return X(self, self._once("ShaderNodeLightPath").outputs[out])

    def cam(self, out: str = "View Distance") -> X:
        return X(self, self._once("ShaderNodeCameraData").outputs[out])

    def tc(self, out: str = "Object") -> X:
        return self.call("ShaderNodeTexCoord", out=out)

    def image(
        self,
        path: str,
        vec: X | None = None,
        out: str = "Color",
        interp: str = "Linear",
        ext: str = "CLIP",
        colorspace: str = "Non-Color",
    ) -> X:
        k = (path, None if vec is None else vec.s.as_pointer(), interp, ext)
        if k not in self._images:
            im = bpy.data.images.load(path, check_existing=True)
            _ = setup(im.colorspace_settings, name=colorspace)
            n = self.node("ShaderNodeTexImage", image=im, interpolation=interp, extension=ext)
            self.put(n.inputs[0], vec)
            self._images[k] = n
        return X(self, self._images[k].outputs[out])

    def emission(self, col: Arg, strength: Num = 1.0) -> X:
        return self.call("ShaderNodeEmission", {0: col, 1: strength})

    def transparent(self, col: Arg = (1, 1, 1, 1)) -> X:
        return self.call("ShaderNodeBsdfTransparent", {0: col})

    def mixsh(self, f: Num, a: X, b: X) -> X:
        return self.call("ShaderNodeMixShader", {0: f, 1: a, 2: b})

    def addsh(self, a: X, b: X) -> X:
        return self.call("ShaderNodeAddShader", {0: a, 1: b})

    # ---- geometry side
    def named(self, name: str, kind: str = "FLOAT") -> X:
        return self.call("GeometryNodeInputNamedAttribute", {0: name}, out=0, data_type=kind)

    def store(self, geo: X, name: str, v: Arg, kind: str = "FLOAT", domain: str = "POINT", sel: Num | None = None) -> X:
        n = self.node("GeometryNodeStoreNamedAttribute", data_type=kind, domain=domain)
        self.put(n.inputs["Geometry"], geo)
        self.put(n.inputs["Name"], name)
        self.put(n.inputs["Value"], v)
        if sel is not None:
            self.put(n.inputs["Selection"], sel)
        return X(self, n.outputs[0])

    def pos(self) -> X:
        return self.call("GeometryNodeInputPosition")

    def index(self) -> X:
        return self.call("GeometryNodeInputIndex")

    def setpos(self, geo: X, p: Arg | None = None, offset: Arg | None = None, sel: Num | None = None) -> X:
        ins = {"Geometry": geo, "Position": p, "Offset": offset, "Selection": sel}
        return self.call("GeometryNodeSetPosition", ins)

    def setmat(self, geo: X, mat: bpy.types.Material) -> X:
        n = self.node("GeometryNodeSetMaterial")
        self.put(n.inputs["Geometry"], geo)
        bl.put(n.inputs["Material"], mat)
        return X(self, n.outputs[0])

    def join(self, *geos: X) -> X:
        n = self.node("GeometryNodeJoinGeometry")
        for q in geos:
            _ = self.link(q.s, n.inputs[0])
        return X(self, n.outputs[0])

    def delete(self, geo: X, sel: Num, domain: str = "POINT") -> X:
        return self.call("GeometryNodeDeleteGeometry", {"Geometry": geo, "Selection": sel}, domain=domain)

def shader(name: str) -> tuple[bpy.types.Material, G, Finish]:
    """-> material, G, finish(shader X)"""
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = bl.tree(m)
    nt.nodes.clear()
    o = nt.nodes.new("ShaderNodeOutputMaterial")
    g = G(nt)

    def done(sh: X, volume: bool = False, disp: X | None = None) -> bpy.types.Material:
        _ = g.link(sh.s, o.inputs["Volume" if volume else "Surface"])
        if disp is not None:
            _ = g.link(disp.s, o.inputs["Displacement"])
        return m

    return m, g, done

def geonodes(name: str) -> tuple[bpy.types.GeometryNodeTree, G, X, Callable[[X], bpy.types.GeometryNodeTree]]:
    """-> tree, G, input geometry X, finish(geometry X)"""
    t = bl.geometry_group(name)
    _ = bl.plug(t, "Geometry", "NodeSocketGeometry")
    _ = bl.plug(t, "Geometry", "NodeSocketGeometry", "OUTPUT")
    t.is_modifier = True
    g = G(t)
    gi = t.nodes.new("NodeGroupInput")
    go = t.nodes.new("NodeGroupOutput")

    def done(x: X) -> bpy.types.GeometryNodeTree:
        _ = t.links.new(x.s, go.inputs[0])
        return t

    return t, g, X(g, gi.outputs[0]), done

def attach(o: bpy.types.Object, tree: bpy.types.GeometryNodeTree, name: str = "GN") -> bpy.types.NodesModifier:
    return bl.nodes_modifier(o, tree, name)

def lin(h: str) -> tuple[float, float, float, float]:
    h = h.lstrip("#")
    c = [int(h[i : i + 2], 16) / 255 for i in (0, 2, 4)]
    r, g, b = (x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4 for x in c)
    return r, g, b, 1.0
