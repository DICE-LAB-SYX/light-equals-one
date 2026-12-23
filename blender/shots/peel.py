from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from contextlib import suppress
import hashlib
import json
import math
import os
import time
from typing import Final, Literal, NamedTuple, final

from blender.lib import (
    baton,
    lean as _lean,  # LEAN=-air: S16 without its two short cuts (Front.rest, the distance test in Front.air)
)
from blender.lib.opus_lib import aim
from char.lib import anim, dyn, face
from char.lib.anim import Actor, Spot
from common import bl
from common.bl import find, material_cycles, mesh, object_cycles, put, scene, setup, tree
from common.kinds import F32, F64, Bools, Floats, Ints, Point, Row, Vec, xyz
from common.paths import ROOT
from common.say import say

import bmesh
import bpy
from bpy_extras import anim_utils
from mathutils import Quaternion, Vector
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

type Socket = bpy.types.NodeSocket
type Number = float | Socket
type Triple = Sequence[float] | Socket
type Mixed = Literal["FLOAT", "VECTOR", "RGBA"]
type Grip = str | tuple[Point, Point, Point]
type Stage = Literal["final", "clay", "wire"]
type Points = Sequence[Vec] | Floats
type Handler = Callable[[bpy.types.Scene], None]

PAPER: Final[Point] = (0.938, 0.879, 0.799)
INKC: Final[Point] = (0.0165, 0.0094, 0.0085)
ACC: Final[Point] = (0.80, 0.115, 0.022)
LIGHT: Final[Point] = (1.0, 0.93, 0.80)
PX: Final[float] = (
    36.0 / 2560.0
)  # size of one picture pixel at distance 1 for a 1 mm lens, divided by the focal length later
# the two ends and the result of a mix node, for every kind of it
MIX: Final[dict[Mixed, tuple[int, int, int]]] = {"FLOAT": (2, 3, 0), "VECTOR": (4, 5, 1), "RGBA": (6, 7, 2)}

def _end(v: Number | Sequence[float], kind: Mixed) -> Number | Sequence[float]:
    """One end of a mix node: a colour of three numbers gets its fourth."""
    if isinstance(v, (bpy.types.NodeSocket, float, int)):
        return v
    return (*v, 1) if kind == "RGBA" and len(v) == 3 else tuple(v)

# ------------------------------------------------------------------ node helper for shader and geometry node trees
@final
class Writer:
    """Tiny node writer. Sockets or numbers can be mixed freely."""

    def __init__(self, nt: bpy.types.ShaderNodeTree | bpy.types.GeometryNodeTree) -> None:
        self.nt: bpy.types.ShaderNodeTree | bpy.types.GeometryNodeTree = nt
        self.shader: bool = nt.bl_idname == "ShaderNodeTree"
        self._f: Socket | None = None

    def n(self, t: str, **kw: float | str) -> bpy.types.Node:
        n = self.nt.nodes.new(t)
        for k, v in kw.items():
            if k in n.inputs:
                put(n.inputs[k], v)
            else:
                _ = setup(n, **{k: v})
        return n

    def set(self, sock: Socket, v: Number | Sequence[float] | None) -> None:
        if isinstance(v, bpy.types.NodeSocket):
            _ = self.nt.links.new(v, sock)
        elif v is not None:
            put(sock, v)

    def m(self, op: str, a: Number, b: Number | None = None, c: Number | None = None, clamp: bool = False) -> Socket:
        n = self.n("ShaderNodeMath", operation=op, use_clamp=clamp)
        for i, x in enumerate((a, b, c)):
            self.set(n.inputs[i], x)
        return n.outputs[0]

    def add(self, a: Number, b: Number) -> Socket:
        return self.m("ADD", a, b)

    def sub(self, a: Number, b: Number) -> Socket:
        return self.m("SUBTRACT", a, b)

    def mul(self, a: Number, b: Number, *more: Number) -> Socket:
        r = self.m("MULTIPLY", a, b)
        for x in more:
            r = self.m("MULTIPLY", r, x)
        return r

    def v(
        self, op: str, a: Triple, b: Triple | None = None, c: Triple | None = None, scale: Number | None = None
    ) -> Socket:
        n = self.n("ShaderNodeVectorMath", operation=op)
        for i, x in enumerate((a, b, c)):
            self.set(n.inputs[i], x)
        if scale is not None:
            self.set(n.inputs["Scale"], scale)
        return n.outputs["Value"] if op in ("LENGTH", "DISTANCE", "DOT_PRODUCT") else n.outputs[0]

    def xyz(self, x: Number = 0.0, y: Number = 0.0, z: Number = 0.0) -> Socket:
        n = self.n("ShaderNodeCombineXYZ")
        for i, q in enumerate((x, y, z)):
            self.set(n.inputs[i], q)
        return n.outputs[0]

    def sep(self, v: Triple) -> tuple[Socket, Socket, Socket]:
        n = self.n("ShaderNodeSeparateXYZ")
        self.set(n.inputs[0], v)
        return n.outputs[0], n.outputs[1], n.outputs[2]

    def ramp(
        self, x: Number, a: Number, b: Number, lo: Number = 0.0, hi: Number = 1.0, mode: str = "SMOOTHSTEP"
    ) -> Socket:
        n = self.n("ShaderNodeMapRange", interpolation_type=mode, clamp=True)
        for k, q in (("Value", x), ("From Min", a), ("From Max", b), ("To Min", lo), ("To Max", hi)):
            self.set(n.inputs[k], q)
        return n.outputs[0]

    def lerp(
        self, f: Number, a: Number | Sequence[float], b: Number | Sequence[float], kind: Mixed = "FLOAT"
    ) -> Socket:
        n = self.n("ShaderNodeMix", data_type=kind)
        first, second, out = MIX[kind]
        self.set(n.inputs[0], f)
        self.set(n.inputs[first], _end(a, kind))
        self.set(n.inputs[second], _end(b, kind))
        return n.outputs[out]

    def noise(self, v: Triple, scale: float, detail: float = 2.0) -> Socket:
        n = self.n("ShaderNodeTexNoise", noise_dimensions="3D")
        self.set(n.inputs["Vector"], v)
        put(n.inputs["Scale"], scale)
        put(n.inputs["Detail"], detail)
        return n.outputs[0]

    # time
    def frame(self) -> Socket:
        if self._f is None:
            if self.shader:
                n = self.n("ShaderNodeValue")
                n.label = "frame"
                bl.driver(n.outputs[0], "default_value").expression = "frame"
                self._f = n.outputs[0]
            else:
                self._f = self.n("GeometryNodeInputSceneTime").outputs["Frame"]
        return self._f

    # attributes
    def attr(self, name: str, kind: str = "FLOAT") -> Socket:
        if self.shader:
            n = self.n("ShaderNodeAttribute", attribute_name=name)
            return n.outputs["Vector" if kind == "FLOAT_VECTOR" else "Color" if kind == "FLOAT_COLOR" else "Factor"]
        n = self.n("GeometryNodeInputNamedAttribute", data_type=kind)
        put(n.inputs["Name"], name)
        return n.outputs[0]

    def store(self, geo: Socket, name: str, val: Number) -> Socket:
        n = self.n("GeometryNodeStoreNamedAttribute", data_type="FLOAT", domain="POINT")
        put(n.inputs["Name"], name)
        self.set(n.inputs["Geometry"], geo)
        self.set(n.inputs["Value"], val)
        return n.outputs[0]

    def pos(self) -> Socket:
        return (
            self.n("ShaderNodeNewGeometry").outputs["Position"]
            if self.shader
            else self.n("GeometryNodeInputPosition").outputs[0]
        )

    def cam(self) -> tuple[Socket, Socket]:
        """geometry nodes: (camera position in object space, world size of one pixel at distance 1)"""
        c = self.n("GeometryNodeInputActiveCamera")
        o = self.n("GeometryNodeObjectInfo", transform_space="RELATIVE")
        self.set(o.inputs["Object"], c.outputs[0])
        i = self.n("GeometryNodeCameraInfo")
        self.set(i.inputs[0], c.outputs[0])
        return o.outputs["Location"], self.m("DIVIDE", PX, i.outputs["Focal Length"])

def gtree(name: str) -> tuple[bpy.types.GeometryNodeTree, Writer, Socket, Socket]:
    g = bl.geometry_group(name)
    _ = bl.plug(g, "Geometry", "NodeSocketGeometry")
    _ = bl.plug(g, "Geometry", "NodeSocketGeometry", "OUTPUT")
    i = g.nodes.new("NodeGroupInput")
    o = g.nodes.new("NodeGroupOutput")
    return g, Writer(g), i.outputs[0], o.inputs[0]

def gmod(o: bpy.types.Object, g: bpy.types.GeometryNodeTree, name: str | None = None) -> bpy.types.NodesModifier:
    return bl.nodes_modifier(o, g, name or g.name)

def smat(name: str) -> tuple[bpy.types.Material, Writer, bpy.types.Node]:
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = tree(m)
    nt.nodes.clear()
    o = nt.nodes.new("ShaderNodeOutputMaterial")
    return m, Writer(nt), o

def curve_shape(kind: str = "THICK_LINEAR") -> None:
    bl.curves_cycles(scene()).shape = kind

# ------------------------------------------------------------------ strokes: lines drawn in time
def curves_obj(
    name: str,
    ps: Floats,
    sizes: Iterable[int],
    attrs: dict[str, tuple[Floats, bl.Domain]],
    mat: bpy.types.Material | None = None,
) -> bpy.types.Object:
    """ps (n,3) points, sizes per curve, attrs {name:(array,domain)} -> object made of hair curves (straight
    segments)."""
    cu = bpy.data.hair_curves.new(name)
    cu.add_curves([int(x) for x in sizes])
    bl.fill(cu.position_data, "vector", np.asarray(ps, "f4").ravel())
    cu.set_types(type="POLY")
    for k, (values, dom) in attrs.items():
        a = np.asarray(values, "f4")
        vec = a.ndim == 2
        bl.layer(cu, k, "FLOAT_VECTOR" if vec else "FLOAT", dom).data.foreach_set(
            "vector" if vec else "value", a.ravel()
        )
    if mat:
        cu.materials.append(mat)
    o = bpy.data.objects.new(name, cu)
    scene().collection.objects.link(o)
    return o

def ease_pen(u: F64) -> F64:
    return u * u * (3 - 2 * u)

def _pen(u: F64) -> F64:
    """A hand starts and brakes: position u is reached at this time."""
    t = np.linspace(0, 1, 257)
    return np.interp(u, ease_pen(t), t)

@final
class Hinge(NamedTuple):
    """A stroke lies folded flat on the paper and stands up round the axis `along` through `at`: from frame `up` on, for
    `took` frames, by the angle -`turn`."""

    at: Point
    along: Point
    up: float
    took: float
    turn: float = -math.pi / 2

FLAT: Final[Hinge] = Hinge(at=(0, 0, 0), along=(1, 0, 0), up=-1e5, took=1.0, turn=0.0)

@final
class _Tip(NamedTuple):
    """Where the tip of a stroke is while it is drawn."""

    start: float
    end: float
    frames: F64
    points: F64

@final
class Strokes:
    """Collects strokes, then builds one curves object. Times are film frames, widths picture pixels (2560 wide) at
    any distance.
    tone 0 ink (fresh lines glow orange first), -1 ink at once, 1 orange construction line, 2 stays light. te: frame
    at which the stroke has faded."""

    def __init__(self, seed: int = 1) -> None:
        self.lines: list[F64] = []
        self.sz: list[int] = []
        self.td: list[F64] = []
        self.w: list[F64] = []
        self.tone: list[F64] = []
        self.te: list[F64] = []
        self.al: list[F64] = []
        self.h0: list[F64] = []
        self.ha: list[F64] = []
        self.hu: list[F64] = []
        self.hang: list[F64] = []
        self.hd: list[F64] = []
        self.crowds: set[int] = set()  # what many() has added, thousands of lines in one piece
        self.rng: np.random.Generator = np.random.default_rng(seed)

    def add(
        self,
        ps: F64,
        t0: float,
        t1: float,
        w: float = 2.0,
        tone: float = 0.0,
        te: float = 1e6,
        alpha: float = 1.0,
        hinge: Hinge | None = None,
        press: float = 0.25,
        linear: bool = False,
        taper: bool = True,
    ) -> F64:
        n = len(ps)
        d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(ps, axis=0), axis=1))]
        u = d / max(d[-1], 1e-9)
        td = t0 + (t1 - t0) * (u if linear else _pen(u))
        ww = np.full(n, float(w))
        if press:
            ww *= 1 - press * 0.5 + press * np.sin(np.pi * np.clip(u, 0, 1)) ** 0.7 * (1 if taper else 0)
        self.lines.append(ps)
        self.sz.append(n)
        self.td.append(td)
        self.w.append(ww)
        self.tone.append(np.full(n, float(tone)))
        self.te.append(np.full(n, float(te)))
        self.al.append(np.full(n, float(alpha)))
        fold = hinge or FLAT
        self.h0.append(np.tile(np.asarray(fold.at, float), (n, 1)))
        self.ha.append(np.tile(np.asarray(fold.along, float), (n, 1)))
        self.hu.append(np.full(n, float(fold.up)))
        self.hd.append(np.full(n, float(fold.took)))
        self.hang.append(np.full(n, float(fold.turn)))
        return td

    def line(
        self,
        a: Row,
        b: Row,
        t0: float,
        t1: float,
        w: float = 2.0,
        seg: int | None = None,
        over: float = 0.0,
        wob: float = 0.0,
        *,
        tone: float = 0.0,
        te: float = 1e6,
        alpha: float = 1.0,
        hinge: Hinge | None = None,
        press: float = 0.25,
        linear: bool = False,
    ) -> F64:
        """Straight ruled line. over: overshoot in metres past both ends (a draughtsman's crossing corners), wob: hand
        tremor in metres."""
        p0, p1 = np.asarray(a, float), np.asarray(b, float)
        ls = np.linalg.norm(p1 - p0) + 1e-9
        d = (p1 - p0) / ls
        p0, p1 = p0 - d * over, p1 + d * over
        n = max(2, int(seg or min(40, 2 + ls / 4)))
        u = np.linspace(0, 1, n)[:, None]
        p = p0 + (p1 - p0) * u
        if wob:
            p = p + np.cumsum(self.rng.normal(size=p.shape), 0) * wob * 0.2 * np.sin(np.pi * u) * np.array([1, 1, 0.0])
        return self.add(p, t0, t1, w, tone=tone, te=te, alpha=alpha, hinge=hinge, press=press, linear=linear)

    def arc(
        self,
        c: Row,
        r: float,
        a0: float,
        a1: float,
        t0: float,
        t1: float,
        w: float = 2.0,
        x: Row = (1, 0, 0),
        y: Row = (0, 1, 0),
        n: int | None = None,
        *,
        tone: float = 0.0,
        te: float = 1e6,
        alpha: float = 1.0,
        hinge: Hinge | None = None,
    ) -> F64:
        across, up = np.asarray(x, float), np.asarray(y, float)
        a = np.linspace(a0, a1, n or max(8, int(abs(a1 - a0) * 14)))[:, None]
        p = np.asarray(c, float) + r * (np.cos(a) * across + np.sin(a) * up)
        return self.add(p, t0, t1, w, tone=tone, te=te, alpha=alpha, hinge=hinge)

    def text(
        self,
        txt: str,
        at: Row,
        h: float,
        t0: float,
        t1: float,
        w: float = 1.6,
        x: Row = (1, 0, 0),
        y: Row = (0, 1, 0),
        align: Literal["l", "c", "r"] = "c",
    ) -> None:
        """Single-line technical lettering, drawn stroke after stroke. h: cap height in metres."""
        across, up = np.asarray(x, float), np.asarray(y, float)
        p0 = np.asarray(at, float)
        gs = [FONT.get(ch) or FONT.get(ch.upper()) or GAP for ch in txt]
        ws = sum(g.wide + 0.22 for g in gs) - 0.22
        px = -ws / 2 if align == "c" else -ws if align == "r" else 0.0
        n = sum(len(g.lines) for g in gs)
        j = 0
        for g in gs:
            for line in g.lines:
                q = np.asarray(line, float)
                a = t0 + (t1 - t0) * j / max(n, 1)
                b = t0 + (t1 - t0) * (j + 1) / max(n, 1)
                _ = self.add(p0 + (q[:, :1] + px) * h * across + q[:, 1:] * h * up, a, b, w, press=0.0, linear=True)
                j += 1
            px += g.wide + 0.22

    def many(self, es: F32, td: F64, w: float | F64 = 1.2, tone: float = 0.0, al: float | F64 = 1.0) -> None:
        """thousands of short straight lines at once: es (n,2,3), td (n,2) frames, al number or (n,)"""
        n = len(es)

        def f(v: float | F64) -> F64:
            return np.repeat(np.broadcast_to(np.asarray(v, float), (n,)), 2)

        self.lines.append(np.asarray(es, float).reshape(-1, 3))
        self.sz.extend([2] * n)
        self.td.append(np.asarray(td, float).ravel())
        self.w.append(f(w))
        self.tone.append(f(tone))
        self.te.append(np.full(2 * n, 1e6))
        self.al.append(f(al))
        self.h0.append(np.zeros((2 * n, 3)))
        self.ha.append(np.tile((1.0, 0, 0), (2 * n, 1)))
        self.hu.append(np.full(2 * n, -1e5))
        self.hang.append(np.zeros(2 * n))
        self.hd.append(np.ones(2 * n))
        self.crowds.add(len(self.lines) - 1)

    def heads(
        self, f1: float = 1e9, size: float = 3.0, halo: float = 5.5, most: int = 220, name: str = "HEADS"
    ) -> list[bpy.types.Object]:
        """A spark of light on the tip of every stroke that is being drawn (until frame f1). Call after the strokes
        are added."""
        ls: list[_Tip] = []
        for i, (p, td, c, a, an, hu) in enumerate(
            zip(self.lines, self.td, self.h0, self.ha, self.hang, self.hu, strict=True)
        ):
            if i in self.crowds or td[0] > f1 or self.tone[i][0] < -0.5:
                continue  # ink strokes carry no spark: a rose full of sparks would be an orange disc on white
            at = p
            if hu[0] > -1e4 and abs(an[0]) > 1e-6:
                axis: F64 = a[0]
                k = axis / np.linalg.norm(axis)
                v = p - c
                ca, sa = math.cos(an[0]), math.sin(an[0])
                at = c + v * ca + np.cross(k, v) * sa + k * (v @ k)[:, None] * (1 - ca)
            ls.append(_Tip(td[0], td[-1], td, at))
        t0 = np.array([tip.start for tip in ls])
        t1 = np.array([tip.end for tip in ls])
        obs: list[bpy.types.Object] = []
        for kind, r, m in (
            ("core", size, flat_mat(name + "_core", (1.0, 0.42, 0.10), 1.0, strength=1.7)),
            ("halo", size * halo, _halo_mat(name + "_halo")),
        ):
            pc = bpy.data.pointclouds.new(f"{name}_{kind}")
            pc.resize(most)
            _ = bl.layer(pc, "on", "FLOAT", "POINT")
            pc.materials.append(m)
            o = bpy.data.objects.new(pc.name, pc)
            scene().collection.objects.link(o)
            g, t, gi, go = gtree(pc.name + "_gn")
            c, px = t.cam()
            sr = t.n("GeometryNodeSetPointRadius")
            t.set(sr.inputs[0], gi)
            t.set(sr.inputs["Radius"], t.mul(0.5 * r, px, t.v("DISTANCE", t.pos(), c), t.attr("on")))
            t.set(go, sr.outputs[0])
            _ = gmod(o, g)
            o.visible_shadow = False
            obs.append(o)

        def up(sc: bpy.types.Scene, *_dg: bpy.types.Depsgraph | None) -> None:
            f = sc.frame_current_final
            ii = np.where((t0 <= f) & (t1 + 0.6 >= f) & (f <= f1 + 1))[0]
            ii = ii[np.linspace(0, len(ii) - 1, min(most, len(ii))).astype(int)] if len(ii) else ii
            qs = np.zeros((most, 3), "f4")
            on = np.zeros(most, "f4")
            for j, i in enumerate(ii):
                qs[j] = [np.interp(f, ls[i].frames, ls[i].points[:, k]) for k in range(3)]
                on[j] = 1.0 if f <= t1[i] else 0.5
            for o in obs:
                pc = bl.cloud(o)
                bl.fill(pc.points, "co", qs.ravel())
                bl.layer_of(pc, "on").data.foreach_set("value", on)
                pc.update_tag()

        bpy.app.handlers.frame_change_pre.append(up)
        return obs

    def build(
        self,
        name: str = "STROKES",
        cool: float = 7.0,
        hot: float = 1.0,
        fade: tuple[float, float] = (0.0, 1.0),
        mat: bpy.types.Material | None = None,
        px_pow: float = 1.0,
        ref: float = 60.0,
    ) -> bpy.types.Object:
        a_all: dict[str, tuple[Floats, bl.Domain]] = {
            "td": (np.concatenate(self.td), "POINT"),
            "w": (np.concatenate(self.w), "POINT"),
            "tone": (np.concatenate(self.tone), "POINT"),
            "te": (np.concatenate(self.te), "POINT"),
            "al": (np.concatenate(self.al), "POINT"),
        }
        hinged = any(x[0] > -1e4 for x in self.hu)
        if hinged:
            a_all["h0"] = (np.concatenate(self.h0), "POINT")
            a_all["ha"] = (np.concatenate(self.ha), "POINT")
            a_all["hu"] = (np.concatenate(self.hu), "POINT")
            a_all["hd"] = (np.concatenate(self.hd), "POINT")
            a_all["hang"] = (np.concatenate(self.hang), "POINT")
        o = curves_obj(
            name=name,
            ps=np.concatenate(self.lines),
            sizes=self.sz,
            attrs=a_all,
            mat=mat or stroke_mat(name + "_m", cool, hot, fade),
        )
        g, t, gi, go = gtree(name + "_gn")
        f = t.frame()
        # both of them hang loose: strokes that have not begun or are gone get the radius 0 further down
        _ = t.n("GeometryNodeDeleteGeometry", domain="CURVE")
        _ = t.n("GeometryNodeFieldMinAndMax", domain="CURVE")
        geo = gi
        if hinged:
            u = t.m("DIVIDE", t.sub(f, t.attr("hu")), t.attr("hd"))
            e = spring_nodes(t, u)
            ang = t.mul(t.attr("hang"), t.sub(1.0, e))
            vr = t.n("ShaderNodeVectorRotate", rotation_type="AXIS_ANGLE")
            t.set(vr.inputs["Vector"], t.pos())
            t.set(vr.inputs["Center"], t.attr("h0", "FLOAT_VECTOR"))
            t.set(vr.inputs["Axis"], t.attr("ha", "FLOAT_VECTOR"))
            t.set(vr.inputs["Angle"], ang)
            sp = t.n("GeometryNodeSetPosition")
            t.set(sp.inputs["Geometry"], geo)
            t.set(sp.inputs["Position"], vr.outputs[0])
            geo = sp.outputs[0]
        c, px = t.cam()
        d = t.v("DISTANCE", t.pos(), c)
        w = t.attr("w")
        live = t.m("GREATER_THAN", f, t.sub(t.attr("td"), 1.5))
        dd = t.mul(t.m("POWER", t.m("DIVIDE", d, ref), px_pow), ref) if px_pow != 1.0 else d
        r = t.mul(0.5, w, px, dd, live)
        sr = t.n("GeometryNodeSetCurveRadius")
        t.set(sr.inputs[0], geo)
        t.set(sr.inputs["Radius"], r)
        t.set(go, sr.outputs[0])
        _ = gmod(o, g)
        return o

def spring_nodes(t: Writer, u: Socket, z: float = 0.55, wn: float = 7.5) -> Socket:
    """0 before u=0, then a damped swing that settles on 1 (u in units of the duration)."""
    uu = t.m("MAXIMUM", u, 0.0)
    wd = wn * math.sqrt(1 - z * z)
    e = t.m("EXPONENT", t.mul(-z * wn, uu))
    c = t.add(t.m("COSINE", t.mul(wd, uu)), t.mul(z * wn / wd, t.m("SINE", t.mul(wd, uu))))
    return t.sub(1.0, t.mul(e, c))

def stroke_mat(
    name: str,
    cool: float = 7.0,
    hot: float = 1.0,
    fade: tuple[float, float] = (0.0, 1.0),
) -> bpy.types.Material:
    """Line of light while it is fresh, then orange, then dry ink. fade=(d0,d1): lines dissolve into the paper between
    these camera distances."""
    m, t, o = smat(name)
    f = t.frame()
    age = t.sub(f, t.attr("td"))
    tone = t.attr("tone")
    base = t.lerp(t.m("MINIMUM", t.m("MAXIMUM", tone, 0.0), 1.0), INKC, ACC, "RGBA")
    k = t.m("MAXIMUM", t.ramp(age, 0.0, cool), t.m("LESS_THAN", tone, -0.5))
    warm = t.lerp(t.ramp(age, 0.0, cool * 0.45), (1.0, 0.36, 0.07), ACC, "RGBA")
    col = t.lerp(t.m("MAXIMUM", t.mul(k, 1.0), t.sub(1.0, hot)), warm, base, "RGBA")
    col = t.lerp(t.ramp(tone, 1.4, 2.0), col, LIGHT, "RGBA")
    st = t.add(1.0, t.mul(1.6 * hot, t.sub(1.0, t.ramp(age, 0.0, cool * 0.3)), t.m("GREATER_THAN", tone, -0.5)))
    vis = t.mul(
        t.m("GREATER_THAN", age, 0.0), t.attr("al"), t.sub(1.0, t.ramp(f, t.sub(t.attr("te"), 8.0), t.attr("te")))
    )
    if fade[1] > 1:
        cd = t.n("ShaderNodeCameraData")
        vis = t.mul(vis, t.ramp(cd.outputs["View Distance"], fade[0], fade[1], 1.0, 0.0))
    em = t.n("ShaderNodeEmission")
    t.set(em.inputs[0], col)
    t.set(em.inputs[1], st)
    tr = t.n("ShaderNodeBsdfTransparent")
    mx = t.n("ShaderNodeMixShader")
    t.set(mx.inputs[0], vis)
    t.set(mx.inputs[1], tr.outputs[0])
    t.set(mx.inputs[2], em.outputs[0])
    t.set(o.inputs["Surface"], mx.outputs[0])
    return m

def _arc(cx: float, cy: float, rx: float, ry: float, a0: float, a1: float, n: int = 9) -> list[tuple[float, float]]:
    return [
        (
            cx + rx * math.cos(math.radians(a0 + (a1 - a0) * i / n)),
            cy + ry * math.sin(math.radians(a0 + (a1 - a0) * i / n)),
        )
        for i in range(n + 1)
    ]

@final
class Glyph(NamedTuple):
    """A letter of the single-line technical alphabet, cap height 1: how far it takes the pen, its lines."""

    wide: float
    lines: list[list[tuple[float, float]]]

GAP: Final[Glyph] = Glyph(0.6, [])  # stands for a letter that the alphabet does not have
FONT: Final[dict[str, Glyph]] = {
    "0": Glyph(0.56, [_arc(0.28, 0.5, 0.28, 0.5, 90, 450, 16)]),
    "1": Glyph(0.30, [[(0.02, 0.80), (0.24, 1), (0.24, 0)]]),
    "2": Glyph(0.54, [[*_arc(0.27, 0.72, 0.25, 0.28, 165, -35, 9), (0, 0), (0.54, 0)]]),
    "3": Glyph(0.54, [[(0.03, 1), (0.5, 1), (0.24, 0.6), *_arc(0.24, 0.3, 0.29, 0.3, 90, -150, 9)]]),
    "4": Glyph(0.58, [[(0.42, 0), (0.42, 1), (0, 0.28), (0.58, 0.28)]]),
    "5": Glyph(0.54, [[(0.5, 1), (0.08, 1), (0.04, 0.55), *_arc(0.25, 0.32, 0.28, 0.31, 125, -145, 9)]]),
    "6": Glyph(0.54, [[(0.42, 1), (0.1, 0.52), *_arc(0.27, 0.3, 0.27, 0.3, 150, -210, 14)]]),
    "7": Glyph(0.52, [[(0, 1), (0.52, 1), (0.16, 0)]]),
    "8": Glyph(0.54, [_arc(0.27, 0.76, 0.22, 0.24, -90, 270, 12), _arc(0.27, 0.27, 0.27, 0.27, 90, 450, 12)]),
    "9": Glyph(0.54, [[*_arc(0.27, 0.7, 0.27, 0.3, -30, 330, 14), (0.12, 0)]]),
    ".": Glyph(0.10, [[(0.04, 0), (0.07, 0.05)]]),
    ",": Glyph(0.10, [[(0.07, 0.05), (0.02, -0.14)]]),
    "-": Glyph(0.40, [[(0.04, 0.45), (0.36, 0.45)]]),
    "+": Glyph(0.5, [[(0.05, 0.45), (0.45, 0.45)], [(0.25, 0.25), (0.25, 0.65)]]),
    "/": Glyph(0.36, [[(0, -0.08), (0.36, 1.06)]]),
    ":": Glyph(0.12, [[(0.05, 0.18), (0.07, 0.22)], [(0.05, 0.62), (0.07, 0.66)]]),
    "=": Glyph(0.46, [[(0.04, 0.34), (0.42, 0.34)], [(0.04, 0.58), (0.42, 0.58)]]),
    " ": Glyph(0.32, []),
    "°": Glyph(0.24, [_arc(0.12, 0.86, 0.11, 0.13, 90, 450, 8)]),
    "×": Glyph(0.44, [[(0.05, 0.15), (0.39, 0.65)], [(0.05, 0.65), (0.39, 0.15)]]),
    "√": Glyph(0.56, [[(0, 0.45), (0.12, 0.5), (0.24, 0), (0.40, 1.05), (0.62, 1.05)]]),
    "Ø": Glyph(0.62, [_arc(0.30, 0.5, 0.27, 0.42, 90, 450, 14), [(0.02, -0.02), (0.60, 1.02)]]),
    "(": Glyph(0.22, [_arc(0.30, 0.5, 0.26, 0.62, 140, 220, 6)]),
    ")": Glyph(0.22, [_arc(-0.08, 0.5, 0.26, 0.62, 40, -40, 6)]),
    "A": Glyph(0.62, [[(0, 0), (0.31, 1), (0.62, 0)], [(0.11, 0.34), (0.51, 0.34)]]),
    "B": Glyph(
        wide=0.54,
        lines=[
            [(0, 0), (0, 1), (0.3, 1), *_arc(0.3, 0.77, 0.2, 0.23, 90, -90, 6), (0, 0.54)],
            [(0.3, 0.54), *_arc(0.3, 0.27, 0.24, 0.27, 90, -90, 6), (0, 0)],
        ],
    ),
    "C": Glyph(0.60, [_arc(0.34, 0.5, 0.34, 0.5, 48, 312, 14)]),
    "D": Glyph(0.60, [[(0, 0), (0, 1), (0.24, 1), *_arc(0.24, 0.5, 0.36, 0.5, 90, -90, 10), (0, 0)]]),
    "E": Glyph(0.48, [[(0.48, 1), (0, 1), (0, 0), (0.48, 0)], [(0, 0.53), (0.38, 0.53)]]),
    "F": Glyph(0.46, [[(0.46, 1), (0, 1), (0, 0)], [(0, 0.53), (0.36, 0.53)]]),
    "G": Glyph(0.62, [[*_arc(0.34, 0.5, 0.34, 0.5, 48, 330, 14), (0.64, 0.44), (0.38, 0.44)]]),
    "H": Glyph(0.58, [[(0, 0), (0, 1)], [(0.58, 0), (0.58, 1)], [(0, 0.52), (0.58, 0.52)]]),
    "I": Glyph(0.06, [[(0.03, 0), (0.03, 1)]]),
    "J": Glyph(0.40, [[(0.36, 1), (0.36, 0.24), *_arc(0.18, 0.22, 0.18, 0.22, 0, -170, 7)]]),
    "K": Glyph(0.54, [[(0, 0), (0, 1)], [(0.50, 1), (0, 0.42)], [(0.16, 0.60), (0.54, 0)]]),
    "L": Glyph(0.44, [[(0, 1), (0, 0), (0.44, 0)]]),
    "M": Glyph(0.70, [[(0, 0), (0.04, 1), (0.35, 0.22), (0.66, 1), (0.70, 0)]]),
    "N": Glyph(0.58, [[(0, 0), (0, 1), (0.58, 0), (0.58, 1)]]),
    "O": Glyph(0.68, [_arc(0.34, 0.5, 0.34, 0.5, 90, 450, 18)]),
    "P": Glyph(0.50, [[(0, 0), (0, 1), (0.26, 1), *_arc(0.26, 0.75, 0.24, 0.25, 90, -90, 7), (0, 0.5)]]),
    "Q": Glyph(0.68, [_arc(0.34, 0.5, 0.34, 0.5, 90, 450, 18), [(0.42, 0.26), (0.68, -0.06)]]),
    "R": Glyph(
        wide=0.54,
        lines=[
            [(0, 0), (0, 1), (0.26, 1), *_arc(0.26, 0.75, 0.24, 0.25, 90, -90, 7), (0, 0.5)],
            [(0.26, 0.50), (0.54, 0)],
        ],
    ),
    "S": Glyph(0.50, [_arc(0.25, 0.75, 0.23, 0.25, 40, 250, 8) + _arc(0.25, 0.26, 0.25, 0.26, 70, -145, 9)]),
    "T": Glyph(0.56, [[(0, 1), (0.56, 1)], [(0.28, 1), (0.28, 0)]]),
    "U": Glyph(0.58, [[(0, 1), (0, 0.3), *_arc(0.29, 0.3, 0.29, 0.3, 180, 360, 9), (0.58, 1)]]),
    "V": Glyph(0.58, [[(0, 1), (0.29, 0), (0.58, 1)]]),
    "W": Glyph(0.80, [[(0, 1), (0.20, 0), (0.40, 0.78), (0.60, 0), (0.80, 1)]]),
    "X": Glyph(0.56, [[(0, 0), (0.56, 1)], [(0, 1), (0.56, 0)]]),
    "Y": Glyph(0.56, [[(0, 1), (0.28, 0.48), (0.56, 1)], [(0.28, 0.48), (0.28, 0)]]),
    "Z": Glyph(0.54, [[(0, 1), (0.54, 1), (0, 0), (0.54, 0)]]),
}

# ------------------------------------------------------------------ paper
def paper_world(col: Point = PAPER, strength: float = 1.0, light: float | None = None) -> bpy.types.Node:
    """Ivory all around. light: how bright the paper is as a light source (camera and mirror rays always see the full
    ivory)."""
    nt = tree(bl.world())
    bg = next(n for n in nt.nodes if n.type == "BACKGROUND")
    put(bg.inputs[0], (*col, 1))
    put(bg.inputs[1], strength)
    if light is not None:
        t = Writer(nt)
        t.shader = True
        lp = t.n("ShaderNodeLightPath")
        see = t.m("MAXIMUM", lp.outputs["Is Camera Ray"], lp.outputs["Is Glossy Ray"])
        t.set(bg.inputs[1], t.lerp(see, light, strength))
    return bg

def paper_ground(
    size: float = 4000,
    z: float = 0.0,
    dark: float = 0.985,
    shadow: Point = (0.70, 0.63, 0.60),
    ao: float = 1.2,
    ao_pow: float = 1.25,
    grain: float = 0.0,
    haze: tuple[float, float] = (60.0, 900.0),
    name: str = "PAPER",
) -> bpy.types.Object:
    """Ivory ground that glows evenly like paper; the only shading is the soft contact shadow under what stands on it.
    dark<1 leaves the faintest horizon."""
    _ = bpy.ops.mesh.primitive_plane_add(size=size, location=(0, 0, z))
    g = bl.picked()
    g.name = name
    m, t, o = smat(name)
    a = t.n("ShaderNodeAmbientOcclusion", samples=16)
    put(a.inputs["Distance"], ao)
    occ = t.m("POWER", a.outputs["AO"], ao_pow)
    cd = t.n("ShaderNodeCameraData")
    hz = t.ramp(cd.outputs["View Distance"], haze[0], haze[1])
    col = t.lerp(occ, tuple(p * s for p, s in zip(PAPER, shadow, strict=True)), PAPER, "RGBA")
    k = t.lerp(hz, dark, 1.0)
    if grain:
        k = t.mul(k, t.add(1 - grain * 0.5, t.mul(grain, t.noise(t.pos(), 3.0, 6.0))))
    em = t.n("ShaderNodeEmission")
    t.set(em.inputs[0], col)
    t.set(em.inputs[1], k)
    t.set(o.inputs["Surface"], em.outputs[0])
    mesh(g).materials.append(m)
    return g

def light_mat(
    name: str,
    core: Point = (1.0, 0.95, 0.86),
    edge: Point = (1.0, 0.27, 0.035),
    power: float = 1.6,
    soft: float = 0.18,
) -> bpy.types.Material:
    """A line of light that also reads on white paper: white heart, orange rim."""
    m, t, o = smat(name)
    lw = t.n("ShaderNodeLayerWeight")
    put(lw.inputs[0], 0.5)
    f = t.ramp(lw.outputs["Facing"], soft, soft + 0.45)
    e = t.n("ShaderNodeEmission")
    t.set(e.inputs[0], t.lerp(f, core, edge, "RGBA"))
    t.set(e.inputs[1], t.lerp(f, power, 1.0))
    t.set(o.inputs["Surface"], e.outputs[0])
    char_aov(t)
    return m

def light_stick(name: str, length: float, r: float, below: float, r1: float | None = None) -> bpy.types.Object:
    """The upright stroke as a thing she can hold: origin = grip, +Z = towards the tip, `below` = part under the
    grip."""
    me = bpy.data.meshes.new(name)
    bm = bmesh.new()
    _ = bmesh.ops.create_cone(bm, cap_ends=True, segments=20, radius1=r, radius2=r1 or r, depth=length)
    bmesh.ops.translate(bm, vec=(0, 0, length / 2 - below), verts=list(bm.verts))
    bm.to_mesh(me)
    bm.free()
    for p in me.polygons:
        p.use_smooth = True
    me.materials.append(light_mat(name + "_m"))
    o = bpy.data.objects.new(name, me)
    scene().collection.objects.link(o)
    o.visible_shadow = False
    return o

def _held(
    rig: bpy.types.Object, o: bpy.types.Object, sd: str, grip: Grip, tip: float, end: float
) -> tuple[bpy.types.Object, Vector, Vector]:
    f = anim.hold_prop(rig, o, f"hand.{sd}", grip)
    w = bl.skeleton(rig).bones[f"hand.{sd}"].head_local
    return o, w + f(tip), w + f(end)

def light_baton(
    rig: bpy.types.Object, sd: str = "R", name: str = "BATON", power: float = 2.0, paper: float = 0.3
) -> tuple[bpy.types.Object, Vector, Vector]:
    """the baton of the whole film (blender/lib/baton.py) in her hand -> (object, tip, butt); the two points are
    rest-space points for anim.Actor.point(f,'hand.R',p)"""
    return baton.hold(rig, sd, name=name, power=power, paper=paper)

def light_pen(
    rig: bpy.types.Object,
    sd: str = "R",
    length: float = 0.17,
    r: float = 0.0042,
    name: str = "PEN",
    grip: Grip = "pen",
) -> tuple[bpy.types.Object, Vector, Vector]:
    """The cursor, now as small as a pen: the writing end is below the grip. -> (object, writing tip, upper end)"""
    return _held(rig, light_stick(name, length, r * 0.8, 0.062, r), sd, grip, -0.062, length - 0.062)

def bake_takes(rig: bpy.types.Object, takes: Sequence[tuple[Actor, int, int, dyn.Cloth]]) -> None:
    """Several performances on one rig, one after the other, each with its own warm-up of cloth and hair (hidden
    cuts). takes: [(Actor,f0,f1,Cloth(preroll=..,wind=..,floor=..,gain=..)),...]"""
    for a, f0, f1, cloth in takes:
        _ = a.bake(f0 - cloth.preroll - 2, f1 + 3)
        _ = dyn.simulate(rig, f0, f1, cloth)
    for a, f0, f1, _cloth in takes:
        _ = a.bake(f0, f1)

def hard_cuts(frames: Sequence[int]) -> None:
    """Cuts inside one script with motion blur on: the last key before every cut is held, and the shutter opens on the
    frame, so no blur runs across a cut."""
    scene().render.motion_blur_position = "START"
    last = {int(f) - 1 for f in frames}
    owners: list[bl.Animated] = [*bpy.data.objects, *bpy.data.cameras]
    n = 0
    for owner in owners:
        data = owner.animation_data
        if data is None or (action := data.action) is None:
            continue
        for fc in anim_utils.action_ensure_channelbag_for_slot(action, data.action_slot or action.slots[0]).fcurves:
            for k in fc.keyframe_points:
                if round(k.co[0]) in last:
                    k.interpolation = "CONSTANT"
                    n += 1
    say("hard cuts", sorted(last), n, "keys")

def cam_flight(cam: bpy.types.Object, keys: Sequence[tuple[int, Point, Point, float]]) -> None:
    """keys [(frame,loc,look,lens)] like cam_path, but monotone between the keys: a camera that flies from .1 m to 100
    m never dips under the paper. Height runs on a log scale."""
    t = [k[0] for k in keys]

    def fl(a: Sequence[float]) -> PchipInterpolator:
        return PchipInterpolator(t, np.array(a, float))

    ls = [k[1] for k in keys]
    ts = [k[2] for k in keys]
    xs = [fl([item[i] for item in ls]) for i in (0, 1)]
    z = fl([math.log(item[2] + 0.05) for item in ls])
    a_all = [fl([item[i] for item in ts]) for i in range(3)]
    fs = fl([math.log(k[3]) for k in keys])
    lens = bl.lens(cam)
    prev: Quaternion | None = None
    for f in range(t[0], t[-1] + 1):
        cam.location = (float(xs[0](f)), float(xs[1](f)), math.exp(float(z(f))) - 0.05)
        q = aim(cam, [float(a(f)) for a in a_all])
        if prev and prev.dot(q) < 0:
            q.negate()
            cam.rotation_quaternion = q
        prev = q.copy()
        _ = cam.keyframe_insert("location", frame=f)
        _ = cam.keyframe_insert("rotation_quaternion", frame=f)
        lens.lens = math.exp(float(fs(f)))
        _ = lens.keyframe_insert("lens", frame=f)

def deform_blur(o: bpy.types.Object, ranges: Sequence[tuple[float, float]] = ()) -> None:
    """Deformation blur of a heavy object only where it really deforms: ranges [(first,last),...]. Camera blur stays."""
    how = object_cycles(o)
    how.use_deform_motion = False
    if ranges:

        def h(sc: bpy.types.Scene, *_dg: bpy.types.Depsgraph | None) -> None:
            now = object_cycles(o)
            if now.use_deform_motion != (v := any(a <= sc.frame_current <= b for a, b in ranges)):
                now.use_deform_motion = v

        bpy.app.handlers.frame_change_pre.append(h)

def visible_from(o: bpy.types.Object, f: float) -> None:
    for g, v in ((0, True), (int(f), False)):
        o.hide_render = v
        o.hide_viewport = v
        _ = o.keyframe_insert("hide_render", frame=g)
        _ = o.keyframe_insert("hide_viewport", frame=g)

def blur_by(table: Sequence[tuple[int, float]]) -> None:
    """Shutter per frame: [(first frame, shutter), ...]; 0 = no motion blur. Drawn faces stay sharp, only fast strokes
    smear."""

    def h(sc: bpy.types.Scene, *_dg: bpy.types.Depsgraph | None) -> None:
        v = next((x for f, x in reversed(table) if f <= sc.frame_current), 0.0)
        r = sc.render
        r.use_motion_blur = v > 0
        if v > 0:
            r.motion_blur_shutter = v

    bpy.app.handlers.frame_change_pre.append(h)

def fine_by(rig: bpy.types.Object, table: Sequence[tuple[int, bool]]) -> None:
    """Her subdivision only where she is large in the picture (it costs seconds per frame): [(first frame,
    True/False), ...]"""
    ls = [m for o in char_meshes(rig) for m in o.modifiers if m.type == "SUBSURF" and m.show_render]

    def h(sc: bpy.types.Scene, *_dg: bpy.types.Depsgraph | None) -> None:
        v = next((x for f, x in reversed(table) if f <= sc.frame_current), True)
        for m in ls:
            if m.show_render != v:
                m.show_render = v

    bpy.app.handlers.frame_change_pre.append(h)

def spp_by(table: Sequence[tuple[int, int]]) -> None:
    """Samples per frame: [(first frame, samples), ...]"""

    def h(sc: bpy.types.Scene, *_dg: bpy.types.Depsgraph | None) -> None:
        bl.scene_cycles(sc).samples = next((n for f, n in reversed(table) if f <= sc.frame_current), table[0][1])

    bpy.app.handlers.frame_change_pre.append(h)

def pen_hand(
    actor: Actor, rest_dir: Vec, pen: Vector, fingers: Vector, sd: str = "R"
) -> tuple[Vector, Vector, Quaternion]:
    """Hand orientation that holds a stick exactly along `pen` while the fingers point roughly along `fingers`.
    rest_dir: the stick in the rest pose (end - tip).
    -> (finger direction, palm normal) for anim.Actor.target, in the space of the given vectors, and the rotation
    itself."""
    f, n = actor.hand0[sd]
    q = anim.between(Vector(xyz(rest_dir)).normalized(), f, pen.normalized(), fingers.normalized())
    return q @ f, q @ n, q

def play_face(
    sid: str,
    takes: Sequence[tuple[Actor, int, int]],
    f0: int,
    f1: int,
    px: int = 2048,
    **track: float | str | Sequence[tuple[float, face.Value]],
) -> str:
    """Drawn face for a shot: the gaze comes from the performance itself. takes: [(Actor,first,last)]. track: further
    face.bake_face keys (blink, mouth, brow...). Baked once per content."""
    gx: list[tuple[int, float]] = []
    gy: list[tuple[int, float]] = []
    for a_all, a, b in takes:
        for f in range(max(a, f0), min(b, f1) + 1):
            _ = a_all.solve(float(f))
            gx.append((f, round(max(-1.0, min(1.0, a_all.gaze[1] / 26.0)), 3)))
            gy.append((f, round(max(-1.0, min(1.0, -a_all.gaze[0] / 18.0)), 3)))
    t: dict[str, float | str | Sequence[tuple[float, face.Value]]] = {"gaze_x": gx, "gaze_y": gy, **track}
    h = hashlib.md5((json.dumps(t, sort_keys=True, default=str) + str(px) + face.version()).encode()).hexdigest()[:8]
    d = ROOT + f"/shots/_cache/face_{sid}_{h}"
    if not os.path.exists(d + "/done"):  # several render processes may start together: one bakes, the others wait
        try:
            os.makedirs(d + ".lock")
            mine = True
        except FileExistsError:
            mine = False
        t_ = time.time()
        while not mine and not os.path.exists(d + "/done") and time.time() - t_ < 240:
            time.sleep(1.0)
        if not os.path.exists(d + "/done"):
            _ = face.bake_face(t, f0, f1, d, px=px)
            with open(d + "/done", "w") as mark:
                _ = mark.write("ok")
        if os.path.isdir(d + ".lock"):
            with suppress(OSError):
                os.rmdir(d + ".lock")
    _ = face.apply_face(None, d)
    return d

def held_stick(
    actor: Actor,
    tipoff: Vec,
    rest_dir: Vec,
    at: Callable[[float], Vector],
    pen: Spot,
    fingers: Spot,
    sd: str = "R",
    elbow: Spot = (0.7, -0.35, -0.8),
) -> anim.ArmPose:
    """Arm target (world) for a stick whose writing tip is at at(t), which points along pen(t) (tip -> upper end)
    while the fingers point about along fingers(t)."""

    def v(x: Spot, t: float) -> Vector:
        return Vector(xyz(x(t) if callable(x) else x))

    def q(t: float) -> tuple[Vector, Vector, Quaternion]:
        return pen_hand(actor, rest_dir, v(pen, t), v(fingers, t), sd)

    return actor.target(
        at=lambda t: at(t) - q(t)[2] @ Vector(xyz(tipoff)),
        elbow=elbow,
        fingers=lambda t: q(t)[0],
        palm=lambda t: q(t)[1],
        space="world",
    )

@final
class _Try(NamedTuple):
    off: float
    bend: float
    actor: Actor

def reach(
    make: Callable[[float], Actor],
    frame: float,
    rest_point: Vec,
    goal: Vec | Callable[[Actor], Vec],
    values: Iterable[float],
    ok: float = 0.008,
    bone: str = "hand.R",
    label: str = "reach",
) -> Actor:
    """Contacts are solved, not guessed: make(v) -> Actor for a growing bend v; the first one whose held point meets
    `goal` at `frame` (within ok metres) is taken."""
    best: _Try | None = None
    for v in values:
        a = make(v)
        d = (a.point(float(frame), bone, rest_point) - Vector(xyz(goal(a) if callable(goal) else goal))).length
        if best is None or d < best.off - 1e-4:
            best = _Try(d, v, a)
        if d <= ok:
            break
    if best is None:
        raise ValueError(f"{label}: no bend to try")
    say(f"INFO {label}: bend {best.bend:.2f}, off by {best.off * 100:.1f} cm at f{frame}")
    return best.actor

# rim of a line that is out: together with the paper behind it a pale orange as light as the paper
EMBER: Final[Point] = (1.0, 0.60, 0.235)

@final
class LightLine:
    """The cursor as a line of light (thread, pen, first written line). White heart, orange rim, soft halo that also
    shows on white paper.
    pts: function f -> list of points, or a fixed list. r: half width in metres; px: never thinner than this many
    pixels. white: 0 = dark surroundings, 1 = paper (function of f allowed). heart 0: plain orange, for thin lines on
    paper (function of f allowed).
    ember: on paper a weak line does not get dark, it gets thin: its light stays, only its density follows the level
    (.10: a third), and its rim turns pale, so that no point of it is darker than the paper. Otherwise a line that is
    out lies there as a grey stick"""

    def __init__(
        self,
        name: str,
        pts: Points | Callable[[float], Points],
        f0: int,
        f1: int,
        r: float = 0.004,
        px: float = 2.2,
        halo: float = 9.0,
        white: float | Callable[[float], float] = 1.0,
        level: float | Callable[[float], float] = 1.0,
        n: int = 24,
        heart: float | Callable[[float], float] = 1.0,
        ember: bool = False,
    ) -> None:
        self.name: str = name
        self.ember: bool = ember
        self.halo: float = halo
        self.fn: Callable[[float], Points] = pts if callable(pts) else (lambda _f: pts)
        self.n: int = n
        self.ctl: bpy.types.Object = bpy.data.objects.new(name + "_CTL", None)
        scene().collection.objects.link(self.ctl)
        self.ctl["white"] = 1.0
        self.ctl["level"] = 1.0
        self.ctl["heart"] = 1.0
        for f in range(int(f0), int(f1) + 1):
            for k, v in (("white", white), ("level", level), ("heart", heart)):
                self.ctl[k] = float(v(f) if callable(v) else v)
            for k in ("white", "level", "heart"):
                _ = self.ctl.keyframe_insert(f'["{k}"]', frame=f)
        self.obs: list[bpy.types.Object] = []
        for kind, k in (("core", 1.0), ("halo", halo)):
            o = curves_obj(
                name=f"{name}_{kind}",
                ps=self.sample(f0),
                sizes=[n],
                attrs={"u": (np.linspace(0, 1, n), "POINT")},
                mat=self.mat(kind),
            )
            g, t, gi, go = gtree(f"{name}_{kind}_gn")
            c, p1 = t.cam()
            d = t.v("DISTANCE", t.pos(), c)
            sr = t.n("GeometryNodeSetCurveRadius")
            t.set(sr.inputs[0], gi)
            rr = t.m("MAXIMUM", r, t.mul(0.5 * px, p1, d))
            t.set(sr.inputs["Radius"], t.mul(rr, k))
            t.set(go, sr.outputs[0])
            _ = gmod(o, g)
            o.visible_shadow = False
            self.obs.append(o)
        bpy.app.handlers.frame_change_pre.append(self.update)

    def sample(self, f: float) -> F64:
        pts = self.fn(f)
        ps = np.asarray(pts, float) if isinstance(pts, np.ndarray) else np.array([xyz(p) for p in pts], float)
        d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(ps, axis=0), axis=1))]
        u = np.linspace(0, float(d[-1]), self.n)
        return np.stack([np.interp(u, d, ps[:, k]) for k in range(3)], 1)

    def update(self, sc: bpy.types.Scene, *_dg: bpy.types.Depsgraph | None) -> None:
        q = self.sample(sc.frame_current_final).astype("f4").ravel()
        for o in self.obs:
            line = bl.strands(o)
            bl.fill(line.position_data, "vector", q)
            line.update_tag()

    def drv(self, t: Writer, prop: str) -> Socket:
        n = t.n("ShaderNodeValue")
        d = bl.driver(n.outputs[0], "default_value")
        v = d.variables.new()
        v.name = "v"
        v.type = "SINGLE_PROP"
        v.targets[0].id = self.ctl
        v.targets[0].data_path = f'["{prop}"]'
        d.expression = "v"
        return n.outputs[0]

    def mat(self, kind: str) -> bpy.types.Material:
        m, t, o = smat(f"{self.name}_{kind}")
        w = self.drv(t, "white")
        lv = self.drv(t, "level")
        lw = t.n("ShaderNodeLayerWeight")
        put(lw.inputs[0], 0.5)
        f = lw.outputs["Facing"]
        e = t.n("ShaderNodeEmission")
        lp = t.n("ShaderNodeLightPath")
        see = t.m("MAXIMUM", lp.outputs["Is Camera Ray"], lp.outputs["Is Glossy Ray"])
        if kind == "core":
            col = t.lerp(
                f=w,
                a=t.lerp(t.ramp(f, 0.5, 1.0), (1.0, 0.90, 0.72), (1.0, 0.62, 0.28), "RGBA"),
                b=t.lerp(
                    f=t.ramp(f, 0.16, 0.62),
                    a=t.lerp(self.drv(t, "heart"), (1.0, 0.24, 0.03), (1.0, 0.93, 0.80), "RGBA"),
                    b=(1.0, 0.25, 0.03),
                    kind="RGBA",
                ),
                kind="RGBA",
            )
            t.set(e.inputs[0], col)
            t.set(e.inputs[1], t.mul(lv, t.lerp(w, 9.0, 1.25)))
            al = t.m("MINIMUM", t.mul(lv, 4.0), 1.0)
            if self.ember:
                rim = t.lerp(t.ramp(lv, 0.1, 1.0, 1.0, 0.0), (1.0, 0.25, 0.03), EMBER, "RGBA")
                col = t.lerp(
                    f=w,
                    a=t.lerp(t.ramp(f, 0.5, 1.0), (1.0, 0.90, 0.72), (1.0, 0.62, 0.28), "RGBA"),
                    b=t.lerp(
                        f=t.ramp(f, 0.16, 0.62),
                        a=t.lerp(self.drv(t, "heart"), (1.0, 0.24, 0.03), (1.0, 0.93, 0.80), "RGBA"),
                        b=rim,
                        kind="RGBA",
                    ),
                    kind="RGBA",
                )
                t.set(e.inputs[0], col)
                t.set(e.inputs[1], t.lerp(w, t.mul(lv, 9.0), t.mul(t.m("MAXIMUM", lv, 1.0), 1.25)))
                al = t.lerp(w, al, t.m("MINIMUM", t.m("POWER", lv, 0.52), 1.0))
        else:
            t.set(e.inputs[0], t.lerp(w, (1.0, 0.55, 0.22), (1.0, 0.50, 0.20), "RGBA"))
            t.set(e.inputs[1], t.lerp(w, 1.6, 1.0))
            al = t.mul(
                t.m("POWER", t.sub(1.0, f), 2.6),
                t.lerp(w, 0.22, 0.56),
                t.m("MINIMUM", lv, 1.5),
                t.ramp(f, 0.5 / self.halo**2, 2.2 / self.halo**2),
            )
        tr = t.n("ShaderNodeBsdfTransparent")
        mx = t.n("ShaderNodeMixShader")
        t.set(mx.inputs[0], t.mul(al, see))
        t.set(mx.inputs[1], tr.outputs[0])
        t.set(mx.inputs[2], e.outputs[0])
        t.set(o.inputs["Surface"], mx.outputs[0])
        material_cycles(m).emission_sampling = "NONE"
        return m

def last_points(
    lo: Point,
    hi: Point,
    n: int,
    f0: int,
    f1: int,
    size: float = 2.4,
    fall: float = 1.1,
    seed: int = 11,
    name: str = "LASTPOINTS",
) -> bpy.types.Object:
    """A few points that are still drifting down when the next shot opens; all of them are gone at f1."""
    r = np.random.default_rng(seed)
    low, high = np.array(lo, float), np.array(hi, float)
    qs = low + (high - low) * r.random((n, 3))
    pc = bpy.data.pointclouds.new(name)
    pc.resize(n)
    bl.fill(pc.points, "co", qs.astype("f4").ravel())
    bl.layer(pc, "r3", "FLOAT_VECTOR", "POINT").data.foreach_set("vector", r.random((n, 3)).astype("f4").ravel())
    o = bpy.data.objects.new(name, pc)
    scene().collection.objects.link(o)
    g, t, gi, go = gtree(name + "_gn")
    x, y, z = t.sep(t.pos())
    a, b, c = t.sep(t.attr("r3", "FLOAT_VECTOR"))
    tau = t.mul(1 / 24.0, t.sub(t.frame(), f0))
    ph = t.mul(6.283, b)
    end = t.add(f0 + (f1 - f0) * 0.45, t.mul((f1 - f0) * 0.55, a))
    vis = t.ramp(t.frame(), t.sub(end, 16.0), end, 1.0, 0.0)
    zz = t.sub(z, t.mul(fall, t.add(0.6, t.mul(0.8, c)), tau))
    vis = t.mul(vis, t.ramp(zz, 0.0, 0.06))
    sw = t.add(0.10, t.mul(0.22, c))
    np_ = t.xyz(
        x=t.add(x, t.mul(sw, t.m("SINE", t.add(ph, t.mul(tau, 2.6))))),
        y=t.add(y, t.mul(sw, t.m("COSINE", t.add(ph, t.mul(tau, 2.1))))),
        z=t.m("MAXIMUM", zz, 0.004),
    )
    geo = t.store(gi, "vis", vis)
    sp = t.n("GeometryNodeSetPosition")
    t.set(sp.inputs["Geometry"], geo)
    t.set(sp.inputs["Position"], np_)
    cp, px = t.cam()
    sr = t.n("GeometryNodeSetPointRadius")
    t.set(sr.inputs[0], sp.outputs[0])
    t.set(sr.inputs["Radius"], t.mul(0.5 * size, px, t.v("DISTANCE", t.pos(), cp), t.add(0.5, t.mul(0.8, a)), vis))
    m, q, out = smat(name + "_m")
    e = q.n("ShaderNodeEmission")
    q.set(e.inputs[0], q.lerp(q.attr("vis"), (0.62, 0.54, 0.50), (0.13, 0.095, 0.082), "RGBA"))
    q.set(out.inputs["Surface"], e.outputs[0])
    sm = t.n("GeometryNodeSetMaterial")
    t.set(sm.inputs[0], sr.outputs[0])
    put(sm.inputs["Material"], m)
    t.set(go, sm.outputs[0])
    _ = gmod(o, g)
    return o

# ------------------------------------------------------------------ the heroine as wireframe / clay (S09, S32)
def char_meshes(rig: bpy.types.Object) -> list[bpy.types.Object]:
    return [
        o
        for o in rig.children_recursive
        if o.type == "MESH" and o.name[:5] != "PEEL_" and o.name.split(".")[0] not in ("BATON", "PEN", "PEN2")
    ]

def _base_of(m: bpy.types.Material | None) -> Point:
    """local colour of a toon material (scene linear); textures leave the plain colour in the socket"""
    nodes = m.node_tree.nodes if m and m.node_tree else ()
    g = next((n for n in nodes if n.type == "GROUP" and "Base" in n.inputs), None)
    return xyz(bl.vector(g.inputs["Base"])) if g else (0.5, 0.4, 0.4)

def tint_attr(o: bpy.types.Object) -> None:
    """point colour 'tint' = local colour pulled towards ink: the colour of the wire lines"""
    me = mesh(o)
    if "tint" in me.attributes:
        return
    bs = np.array([_base_of(m) for m in me.materials] or [(0.5, 0.4, 0.4)], "f4")
    mi = np.zeros(len(me.polygons), np.int32)
    bl.read(me.polygons, "material_index", mi)
    mi = np.clip(mi, 0, len(bs) - 1)
    ls = np.empty(len(me.polygons), np.int32)
    lt = np.empty(len(me.polygons), np.int32)
    bl.read(me.polygons, "loop_start", ls)
    bl.read(me.polygons, "loop_total", lt)
    lv = np.empty(len(me.loops), np.int32)
    bl.read(me.loops, "vertex_index", lv)
    pf = np.repeat(np.arange(len(ls)), lt)
    c = np.zeros((len(me.vertices), 3), "f4")
    n = np.zeros(len(me.vertices), "f4")
    np.add.at(c, lv, bs[mi[pf]])
    np.add.at(n, lv, 1)
    c /= np.maximum(n, 1)[:, None]
    sat = (c.max(1) - c.min(1)) / (c.max(1) + 1e-6)
    # orange and gold parts keep their hue, pale and black ones are drawn in ink
    k = np.clip((sat - 0.72) / 0.12, 0, 1)[:, None]
    ink = np.array(INKC, "f4")
    col = k * (c * 0.80) + (1 - k) * (ink * (1 - 0.25) + 0.25 * np.array([0.16, 0.12, 0.11]))
    bl.layer(me, "tint", "FLOAT_VECTOR", "POINT").data.foreach_set("vector", col.astype("f4").ravel())
    names = {m.name.split(".")[0] for m in me.materials if m}
    fine = not names.isdisjoint(("face", "ear", "skin", "nail", "flower_petal", "orn_gold"))
    keep = mesh_lines(me, 38.0, 0.0085 if fine else 0.0165, strand=0.16 if "HAIR" in names else 0.0).keep
    bl.layer(me, "keep", "FLOAT", "EDGE").data.foreach_set("value", keep.astype("f4"))

def wire_group(
    w: float = 2.0, dens: float = 9.0, name: str = "PEEL_WIRE", bones: bool = False
) -> bpy.types.GeometryNodeTree:
    """Host is a curves object (only those render curves); input socket = the mesh object whose evaluated edges become
    lines."""
    if known := find(bpy.data.node_groups, name):
        return bl.exact(known, bpy.types.GeometryNodeTree)
    g = bl.geometry_group(name)
    _ = bl.plug(g, "Geometry", "NodeSocketGeometry")
    _ = bl.plug(g, "Source", "NodeSocketObject")
    _ = bl.plug(g, "Geometry", "NodeSocketGeometry", "OUTPUT")
    i = g.nodes.new("NodeGroupInput")
    out = g.nodes.new("NodeGroupOutput")
    t = Writer(g)
    oi = t.n("GeometryNodeObjectInfo", transform_space="RELATIVE")
    t.set(oi.inputs["Object"], i.outputs["Source"])
    c, px = t.cam()
    mc = t.n("GeometryNodeMeshToCurve")
    t.set(mc.inputs["Mesh"], oi.outputs["Geometry"])
    d = t.v("DISTANCE", t.pos(), c)
    one = t.mul(px, d)
    if not bones:
        cp = t.n("FunctionNodeCompare", data_type="FLOAT", operation="GREATER_THAN")
        t.set(cp.inputs[0], t.attr("keep"))
        put(cp.inputs[1], 0.5)
        t.set(mc.inputs["Selection"], cp.outputs[0])
    if bones:
        r = t.mul(0.5 * w, one, t.ramp(t.attr("kind"), 0.3, 1.0, 0.0, 1.0, "LINEAR"))
    else:
        ls = t.n("GeometryNodeSplineLength").outputs["Length"]
        r = t.mul(0.5 * w, one, t.ramp(t.m("DIVIDE", ls, one), 0.0, dens, 0.42, 1.0, "LINEAR"))
    sr = t.n("GeometryNodeSetCurveRadius")
    t.set(sr.inputs[0], mc.outputs[0])
    t.set(sr.inputs["Radius"], r)
    sm = t.n("GeometryNodeSetMaterial")
    t.set(sm.inputs[0], sr.outputs[0])
    put(sm.inputs["Material"], flat_mat("PEEL_BONE", ACC, 0.8) if bones else wire_mat())
    t.set(out.inputs[0], sm.outputs[0])
    return g

def wire_host(src: bpy.types.Object, group: bpy.types.GeometryNodeTree, name: str | None = None) -> bpy.types.Object:
    cu = bpy.data.hair_curves.new(name or "PEEL_W_" + src.name)
    o = bpy.data.objects.new(cu.name, cu)
    src.users_collection[0].objects.link(o)
    bl.feed(gmod(o, group), "Socket_1", src)
    o.hide_render = o.hide_viewport = True
    return o

def wire_mat() -> bpy.types.Material:
    if known := find(bpy.data.materials, "PEEL_WIREM"):
        return known
    m, t, o = smat("PEEL_WIREM")
    e = t.n("ShaderNodeEmission")
    t.set(e.inputs[0], t.attr("tint", "FLOAT_VECTOR"))
    t.set(o.inputs["Surface"], e.outputs[0])
    char_aov(t)
    return m

def veil_mat(alpha: float = 0.52, rim: float = 0.16) -> bpy.types.Material:
    """Paper-coloured film over every surface: what lies behind one layer is faint, behind two nearly gone."""
    if known := find(bpy.data.materials, "PEEL_VEIL"):
        return known
    m, t, o = smat("PEEL_VEIL")
    ge = t.n("ShaderNodeNewGeometry")
    lw = t.n("ShaderNodeLayerWeight")
    put(lw.inputs[0], 0.5)
    f = lw.outputs["Facing"]
    col = t.lerp(t.mul(rim, t.m("POWER", f, 2.5)), PAPER, (0.42, 0.30, 0.26), "RGBA")
    e = t.n("ShaderNodeEmission")
    t.set(e.inputs[0], col)
    tr = t.n("ShaderNodeBsdfTransparent")
    lp = t.n("ShaderNodeLightPath")
    al = t.mul(
        t.sub(1.0, ge.outputs["Backfacing"]),
        t.add(alpha, t.mul(0.30, t.m("POWER", f, 3.0))),
        lp.outputs["Is Camera Ray"],
    )
    mx = t.n("ShaderNodeMixShader")
    t.set(mx.inputs[0], al)
    t.set(mx.inputs[1], tr.outputs[0])
    t.set(mx.inputs[2], e.outputs[0])
    t.set(o.inputs["Surface"], mx.outputs[0])
    return m

def char_aov(t: Writer) -> None:
    a = t.n("ShaderNodeOutputAOV", aov_name="char")
    put(a.inputs["Value"], 1.0)

def clay_mat(col: Point = (0.80, 0.77, 0.74)) -> bpy.types.Material:
    if known := find(bpy.data.materials, "PEEL_CLAY"):
        return known
    m, t, o = smat("PEEL_CLAY")
    b = t.n("ShaderNodeBsdfPrincipled")
    put(b.inputs["Base Color"], (*col, 1))
    put(b.inputs["Roughness"], 0.62)
    put(b.inputs["Specular IOR Level"], 0.28)
    t.set(o.inputs["Surface"], b.outputs[0])
    char_aov(t)
    return m

def swap_group(mat: bpy.types.Material, name: str) -> bpy.types.GeometryNodeTree:
    if known := find(bpy.data.node_groups, name):
        return bl.exact(known, bpy.types.GeometryNodeTree)
    g, t, gi, go = gtree(name)
    s = t.n("GeometryNodeSetMaterial")
    t.set(s.inputs[0], gi)
    put(s.inputs["Material"], mat)
    t.set(go, s.outputs[0])
    return g

def skeleton(
    rig: bpy.types.Object,
    joint: float = 5.6,
    node: float = 2.1,
    line: float = 2.3,
    lift: float = 1.2,
    name: str = "PEEL_BONES",
) -> list[bpy.types.Object]:
    """Joints and chain nodes as small dots, bones as thin orange lines, drawn on top of the body. Carried by the
    armature itself."""
    bs = bl.skeleton(rig).bones
    ch: list[str] = list(rig.get("chains", []))
    vs: list[Point] = []
    es: list[tuple[int, int]] = []
    kind: list[float] = []
    grp: list[str] = []
    main = (
        "hips",
        "spine",
        "chest",
        "neck",
        "head",
        "shoulder",
        "upperarm",
        "forearm",
        "hand",
        "thigh",
        "shin",
        "foot",
    )

    def rank(n: str) -> float:
        return 1.0 if n.split(".")[0] in main else 0.55 if any(n.startswith(c + ".") for c in ch) else 0.3

    for b in bs:
        for p in (b.head_local, b.tail_local):
            vs.append(xyz(p))
            grp.append(b.name)
            kind.append(rank(b.name))
        es.append((len(vs) - 2, len(vs) - 1))
    me = bpy.data.meshes.new(name)
    me.from_pydata(vs, es, [])
    bl.layer(me, "kind", "FLOAT", "POINT").data.foreach_set("value", np.array(kind, "f4"))
    o = bpy.data.objects.new(name, me)
    rig.users_collection[0].objects.link(o)
    o.parent = rig
    for i, n in enumerate(grp):
        (find(o.vertex_groups, n) or o.vertex_groups.new(name=n)).add([i], 1.0, "REPLACE")
    _ = setup(bl.modifier(o, "Armature", "ARMATURE"), object=rig)
    g, t, gi, go = gtree(name + "_gn")
    c, px = t.cam()
    p = t.pos()
    d = t.v("DISTANCE", p, c)
    k = t.m("DIVIDE", t.sub(d, lift), d)
    sp = t.n("GeometryNodeSetPosition")
    t.set(sp.inputs["Geometry"], gi)
    t.set(sp.inputs["Position"], t.v("ADD", c, t.v("SCALE", t.v("SUBTRACT", p, c), scale=k)))
    t.set(go, sp.outputs[0])
    _ = gmod(o, g)  # nearer to the lens on the same ray: always in front
    o2 = wire_host(o, wire_group(line, name="PEEL_WIREB", bones=True), "PEEL_BONEL")
    pc = bpy.data.pointclouds.new("PEEL_DOTS")
    o3 = bpy.data.objects.new("PEEL_DOTS", pc)
    rig.users_collection[0].objects.link(o3)
    g, t, gi, go = gtree("PEEL_DOTS_gn")
    c, px = t.cam()
    oi = t.n("GeometryNodeObjectInfo", transform_space="RELATIVE")
    put(oi.inputs["Object"], o)
    mp = t.n("GeometryNodeMeshToPoints")
    t.set(mp.inputs[0], oi.outputs["Geometry"])
    t.set(
        sock=mp.inputs["Radius"],
        v=t.mul(
            px,
            t.v("DISTANCE", t.pos(), c),
            t.lerp(
                f=t.m("GREATER_THAN", t.attr("kind"), 0.8),
                a=t.lerp(t.m("GREATER_THAN", t.attr("kind"), 0.4), 1.2, node),
                b=joint,
            ),
        ),
    )
    s2 = t.n("GeometryNodeSetMaterial")
    t.set(s2.inputs[0], mp.outputs[0])
    put(s2.inputs["Material"], flat_mat("PEEL_JOINT", (0.90, 0.17, 0.03), 1.0, ring=True))
    t.set(go, s2.outputs[0])
    _ = gmod(o3, g)
    o3.hide_render = o3.hide_viewport = True
    return [o, o2, o3]

def _halo_mat(name: str, col: Point = (1.0, 0.50, 0.20), al: float = 0.55) -> bpy.types.Material:
    """a sphere that fades to nothing at its rim: a glow that also shows on white paper"""
    m, t, o = smat(name)
    lw = t.n("ShaderNodeLayerWeight")
    put(lw.inputs[0], 0.5)
    e = t.n("ShaderNodeEmission")
    put(e.inputs[0], (*col, 1))
    tr = t.n("ShaderNodeBsdfTransparent")
    mx = t.n("ShaderNodeMixShader")
    lp = t.n("ShaderNodeLightPath")
    bf = t.n("ShaderNodeNewGeometry").outputs["Backfacing"]
    t.set(
        sock=mx.inputs[0],
        v=t.mul(al, t.m("POWER", t.sub(1.0, lw.outputs["Facing"]), 2.8), lp.outputs["Is Camera Ray"], t.sub(1.0, bf)),
    )
    t.set(mx.inputs[1], tr.outputs[0])
    t.set(mx.inputs[2], e.outputs[0])
    t.set(o.inputs["Surface"], mx.outputs[0])
    return m

def film(objs: Sequence[bpy.types.Object], f0: int, f1: int, alpha: float = 0.46, name: str = "PEEL_FILM") -> None:
    """Real surfaces as a paper film that slowly covers what lies behind them (hidden lines become faint) between f0
    and f1."""
    m, t, o = smat(name)
    ge = t.n("ShaderNodeNewGeometry")
    e = t.n("ShaderNodeEmission")
    put(e.inputs[0], (*PAPER, 1))
    tr = t.n("ShaderNodeBsdfTransparent")
    mx = t.n("ShaderNodeMixShader")
    lp = t.n("ShaderNodeLightPath")
    t.set(
        sock=mx.inputs[0],
        v=t.mul(alpha, t.ramp(t.frame(), f0, f1), t.sub(1.0, ge.outputs["Backfacing"]), lp.outputs["Is Camera Ray"]),
    )
    t.set(mx.inputs[1], tr.outputs[0])
    t.set(mx.inputs[2], e.outputs[0])
    t.set(o.inputs["Surface"], mx.outputs[0])
    material_cycles(m).emission_sampling = "NONE"
    for me in {mesh(o_) for o_ in objs}:
        for k in range(len(me.materials)):
            me.materials[k] = m
    for o_ in objs:
        for f, v in ((0, True), (int(f0), False)):
            o_.hide_render = v
            _ = o_.keyframe_insert("hide_render", frame=f)

def flat_mat(
    name: str, col: Point, alpha: float = 1.0, ring: bool = False, strength: float = 1.0
) -> bpy.types.Material:
    if known := find(bpy.data.materials, name):
        return known
    m, t, o = smat(name)
    e = t.n("ShaderNodeEmission")
    put(e.inputs[1], strength)
    if ring:
        lw = t.n("ShaderNodeLayerWeight")
        put(lw.inputs[0], 0.5)
        # small ring with a paper core
        t.set(e.inputs[0], t.lerp(t.ramp(lw.outputs["Facing"], 0.30, 0.42), PAPER, col, "RGBA"))
    else:
        put(e.inputs[0], (*col, 1))
    if alpha < 1:
        tr = t.n("ShaderNodeBsdfTransparent")
        mx = t.n("ShaderNodeMixShader")
        put(mx.inputs[0], alpha)
        t.set(mx.inputs[1], tr.outputs[0])
        t.set(mx.inputs[2], e.outputs[0])
        t.set(o.inputs["Surface"], mx.outputs[0])
    else:
        t.set(o.inputs["Surface"], e.outputs[0])
    char_aov(t)
    return m

def pass_setup(rig: bpy.types.Object) -> None:
    """Prepare the heroine for three render passes; choose with pass_set(rig,'final'|'clay'|'wire')."""
    ws: list[str] = []
    for o in char_meshes(rig):
        tint_attr(o)
        i = next((k for k, m in enumerate(o.modifiers) if m.type == "SOLIDIFY"), len(o.modifiers))
        o["peel_fine"] = [m.name for m in o.modifiers if m.type == "SUBSURF" and m.show_render]
        for n, g in (
            ("P_wire", swap_group(veil_mat(), "PEEL_VEILG")),
            ("P_clay", swap_group(clay_mat(), "PEEL_CLAYG")),
        ):
            m = gmod(o, g, n)
            m.show_render = m.show_viewport = False
            o.modifiers.move(len(o.modifiers) - 1, i)
        ws.append(wire_host(o, wire_group()).name)
    rig["peel_wire"] = ws + [o.name for o in skeleton(rig)]
    pass_set(rig, "final")

def pass_set(rig: bpy.types.Object, mode: Stage) -> None:
    for o in char_meshes(rig):
        fine: list[str] = list(o.get("peel_fine", ()))
        for m in o.modifiers:
            # 'Fine': the wireframe shows the control mesh as it was modelled, not the subdivided one
            if m.type == "SUBSURF":
                if m.name in fine and m.show_render != (mode != "wire"):
                    m.show_render = mode != "wire"
                continue
            v = mode == "final" if m.type == "SOLIDIFY" else (m.name == "P_" + mode) if m.name[:2] == "P_" else None
            if v is not None and (m.show_render != v):
                m.show_render = v
                m.show_viewport = v
    hidden: list[str] = list(rig.get("peel_wire", ()))
    for n in hidden:
        b = bpy.data.objects[n]
        b.hide_render = b.hide_viewport = mode != "wire"
    rig["peel_mode"] = mode

def pass_schedule(rig: bpy.types.Object, table: Sequence[tuple[int, Stage]]) -> Handler:
    """table: [(first frame, mode), ...]. The right pass is chosen whenever the frame changes, so shots/<id>/%04d.exr
    already holds the pass its style needs."""

    def h(sc: bpy.types.Scene, *_dg: bpy.types.Depsgraph | None) -> None:
        mode = table[0][1]
        for first, later in table:
            if first <= sc.frame_current:
                mode = later
        if rig.get("peel_mode") != mode:
            pass_set(rig, mode)

    bpy.app.handlers.frame_change_pre.append(h)
    return h

# ------------------------------------------------------------------ the wave: a finished set is taken apart (S16)
@final
class Lines(NamedTuple):
    """The edges of a mesh: feature = creases and borders, keep = what is left of them in a wireframe."""

    points: F32
    edges: Ints
    feature: Bools
    keep: Bools

def mesh_lines(me: bpy.types.Mesh, angle: float = 30.0, space: float = 0.34, strand: float = 0.0) -> Lines:
    """Where edge loops lie closer than `space` only every n-th one is kept.
    strand: loops longer than this (metres) are the long lines of a lock of hair: every second one stays, of the rings
    across it only every third"""
    n = len(me.vertices)
    vs = np.empty(n * 3, "f4")
    bl.read(me.vertices, "co", vs)
    vs = vs.reshape(-1, 3)
    es = np.empty(len(me.edges) * 2, np.int32)
    bl.read(me.edges, "vertices", es)
    es = es.reshape(-1, 2)
    m = len(es)
    nf = len(me.polygons)
    if not nf:
        return Lines(vs, es, np.ones(m, bool), np.ones(m, bool))
    ns = np.empty(nf * 3, "f4")
    bl.read(me.polygons, "normal", ns)
    ns = ns.reshape(-1, 3)
    le = np.empty(len(me.loops), np.int32)
    bl.read(me.loops, "edge_index", le)
    lt = np.empty(nf, np.int32)
    bl.read(me.polygons, "loop_total", lt)
    pf = np.repeat(np.arange(nf), lt)
    q = np.argsort(le, kind="stable")
    le, pf = le[q], pf[q]
    first = np.searchsorted(le, np.arange(m))
    cnt = np.searchsorted(le, np.arange(m), side="right") - first
    f0 = np.where(cnt > 0, pf[np.minimum(first, len(pf) - 1)], -1)
    f1 = np.where(cnt > 1, pf[np.minimum(first + 1, len(pf) - 1)], -2)
    feat: Bools = (cnt != 2) | ((ns[np.maximum(f0, 0)] * ns[np.maximum(f1, 0)]).sum(1) < math.cos(math.radians(angle)))
    ls = np.linalg.norm(vs[es[:, 1]] - vs[es[:, 0]], axis=1)
    # edge loops: at a vertex with four edges the two that share no face belong together
    ve = np.concatenate([es[:, 0], es[:, 1]])
    ei = np.concatenate([np.arange(m)] * 2)
    q = np.argsort(ve, kind="stable")
    ve, ei = ve[q], ei[q]
    f = np.searchsorted(ve, np.arange(n))
    c = np.searchsorted(ve, np.arange(n), side="right") - f
    v4 = np.where(c == 4)[0]
    keep = np.ones(m, bool)
    if len(v4) < 8:
        return Lines(vs, es, feat, keep)
    gs = np.stack([ei[f[v4] + k] for k in range(4)], 1)
    sh = np.stack(
        [
            (f0[gs[:, 0]] == f0[gs[:, k]])
            | (f0[gs[:, 0]] == f1[gs[:, k]])
            | (f1[gs[:, 0]] == f0[gs[:, k]])
            | (f1[gs[:, 0]] == f1[gs[:, k]])
            for k in (1, 2, 3)
        ],
        1,
    )
    ok = sh.sum(1) == 2
    gs = gs[ok]
    o = np.argmin(sh[ok], 1) + 1
    r = np.arange(len(gs))
    a0, a1 = gs[:, 0], gs[r, o]
    oth = np.array([[2, 3], [1, 3], [1, 2]])[o - 1]
    b0, b1 = gs[r, oth[:, 0]], gs[r, oth[:, 1]]
    i = np.concatenate([a0, b0])
    j = np.concatenate([a1, b1])
    nc, lab = connected_components(coo_matrix((np.ones(len(i)), (i, j)), shape=(m, m)), directed=False)
    sp = np.zeros(m)
    w = np.zeros(m)
    la, lb = (ls[a0] + ls[a1]) / 2, (ls[b0] + ls[b1]) / 2
    for e, item in ((a0, lb), (a1, lb), (b0, la), (b1, la)):
        np.add.at(sp, e, item)
        np.add.at(w, e, 1)
    cs = np.bincount(lab, sp, nc) / np.maximum(np.bincount(lab, w, nc), 1)
    mv = np.full(nc, n)
    np.minimum.at(mv, lab, es.min(1))
    rank = np.empty(nc, int)
    rank[np.argsort(mv, kind="stable")] = np.arange(nc)
    step = np.where(cs > 1e-6, np.maximum(1, np.round(space / np.maximum(cs, 1e-6))), 1).astype(int)
    if strand:
        long_ = np.bincount(lab, ls, nc) > strand
        step = np.where(long_, 2, 3)
    kl = (rank % step) == 0
    creased = np.bincount(lab, feat.astype(float), nc) / np.maximum(np.bincount(lab, minlength=nc), 1)
    kl |= (creased > 0.6) & ((rank % np.maximum(1, step // 3)) == 0) & (not strand)
    return Lines(vs, es, feat, kl[lab])

CLAYW: Final[Point] = (0.900, 0.865, 0.815)

def scene_edges(
    objs: Sequence[bpy.types.Object],
    angle: float = 30.0,
    near: Callable[[F32], Bools] | None = None,
    wire: bool = True,
    axis: Callable[[bpy.types.Object], Point | None] = lambda _o: None,
    space: float = 0.34,
) -> tuple[F32, F32, F32]:
    """World-space edges of the real meshes. -> P (n,2,3), kind (0 drawn line, 1 mesh line), axis (n,3): x, y and
    height of the upright thing the line belongs to (0 = none).
    space: edge loops closer than this (metres) are thinned out, whole loops at a time, so that the wireframe
    stays airy."""
    dg = bpy.context.evaluated_depsgraph_get()
    cs: dict[str, tuple[F32, Bools]] = {}
    out: list[Floats] = []
    ks: list[F64] = []
    axs: list[F64] = []
    for o in objs:
        if o.type != "MESH" or o.hide_render:
            continue
        own = mesh(o)
        key_ = o.name if o.modifiers else own.name
        if key_ not in cs:
            ob = o.evaluated_get(dg) if o.modifiers else None
            if (made := ob.to_mesh() if ob else own) is None:
                raise TypeError(f"{o.name} has no mesh")
            v, e, feat, keep = mesh_lines(made, angle, space)
            cs[key_] = (v[e[keep]], feat[keep])
            if ob:
                ob.to_mesh_clear()
        q, feat = cs[key_]
        ms = np.array(o.matrix_world)
        w = q @ ms[:3, :3].T + ms[:3, 3]
        keep = np.ones(len(w), bool)
        if near is not None:
            keep = near(w.mean(1))
        if not wire:
            keep &= feat
        if not keep.any():
            continue
        w = w[keep]
        out.append(w)
        ks.append(np.where(feat[keep], 0.0, 1.0))
        axs.append(np.tile(axis(o) or (0, 0, 0.0), (len(w), 1)))
    ps = np.concatenate(out).astype("f4")
    say("PEEL edges", len(ps), "from", len(cs), "meshes")
    return ps, np.concatenate(ks).astype("f4"), np.concatenate(axs).astype("f4")

@final
class _Wire(NamedTuple):
    """An input of a finished material that the wave has taken: what fed it before, what feeds it with the wave."""

    material: bpy.types.Material
    to: Socket
    own: Socket
    wave: Socket

@final
class Front:
    """A front that runs outwards from `c` and starts on frame t0. A point at (squashed) distance d is reached at t0 +
    a*d^p: p<1 = the wave gathers speed.
    Behind it every surface goes through: ink drawing (stages[0] frames), white clay (stages[1]), wireframe
    (stages[2]), then its lines let go:
    upright things shrink to one stroke, everything else breaks into points. Same law in shaders and geometry nodes."""

    def __init__(
        self,
        c: Point,
        t0: float,
        a: float = 2.9,
        p: float = 0.625,
        kz: float = 0.75,
        stages: tuple[float, float, float, float] = (8.0, 8.0, 9.0, 8.0),
        wob: tuple[float, float] = (5.0, 1.3),
        still: float = 8.0,
    ) -> None:
        self.c: Vector = Vector(c)
        self.t0: float = float(t0)
        self.a: float = a
        self.p: float = p
        self.kz: float = kz
        self.d: tuple[float, float, float, float] = (
            stages[0],
            stages[0] + stages[1],
            stages[0] + stages[1] + stages[2],
            sum(stages),
        )
        self.wob: tuple[float, float] = wob
        self.still: float = still
        # the wireframe holds until frame lets[0] + lets[1] * distance, then its lines let go
        self.lets: tuple[float, float] = (1394.0, 0.13)
        # upright strokes are erased from the top down: frame, frames per metre of distance, duration
        self.out: tuple[float, float, float] = (1392.0, 0.22, 7.0)
        # on this note a ring of heavier ink runs outwards through the standing wireframe: frame, metres per frame
        self.pulse: tuple[float, float] = (1379.0, 4.2)
        self.done: list[str] = []
        self.links: list[_Wire] = []
        self.calm: bool | None = None
        self._g: bpy.types.ShaderNodeTree | None = None
        bpy.app.handlers.frame_change_pre.append(self.rest)

    def rest(self, sc: bpy.types.Scene, *_dg: bpy.types.Depsgraph | None) -> None:
        """Until the front starts, the set wears its own materials, not the wave, which makes every stone a thing that
        light might pass (S16: 46 pictures). Only what lies beside the hand keeps it, there its first glow shows."""
        calm = sc.frame_current < self.t0 - 2 and _lean.on("air")
        if calm == self.calm:
            return
        self.calm = calm
        near = (
            {m for o in bpy.data.objects if o.type == "MESH" and self.reach(o) < 3.0 for m in mesh(o).materials}
            if calm
            else set[bpy.types.Material | None]()
        )
        for wire in self.links:
            if wire.material in near and wire.to.name == "Surface":
                continue
            _ = tree(wire.material).links.new(wire.own if calm else wire.wave, wire.to)

    def reach(self, o: bpy.types.Object) -> float:
        """how near the box round an object comes to the middle of the wave, metres"""
        bs = [o.matrix_world @ Vector(xyz(b)) for b in o.bound_box]
        return math.sqrt(
            sum(
                max(min(b[i] for b in bs) - self.c[i], 0.0, self.c[i] - max(b[i] for b in bs)) ** 2
                * (self.kz**2 if i == 2 else 1.0)
                for i in range(3)
            )
        )

    def let(self, t: Writer, d: Socket) -> Socket:
        return t.sub(
            t.frame(), t.add(self.lets[0], t.mul(self.lets[1], d))
        )  # frames since a point was allowed to let go

    def nodes(self, t: Writer, p: Socket) -> tuple[Socket, Socket, Socket]:
        """-> age in frames since the front passed p, metres behind the front, distance"""
        d0 = t.v("LENGTH", t.v("MULTIPLY", t.v("SUBTRACT", p, xyz(self.c)), (1.0, 1.0, self.kz)))
        w = t.add(
            a=t.mul(t.sub(t.noise(p, 0.040, 1.0), 0.5), 2 * self.wob[0]),
            b=t.mul(t.sub(t.noise(p, 0.31, 2.0), 0.5), 2 * self.wob[1]),
        )
        d = t.m("MAXIMUM", t.add(d0, t.mul(w, t.ramp(d0, 2.0, self.still + 14.0))), 0.0)
        t_ = t.add(self.t0, t.mul(self.a, t.m("POWER", d, self.p)))
        f = t.frame()
        age = t.sub(f, t_)
        r = t.m("POWER", t.m("MAXIMUM", t.m("DIVIDE", t.sub(f, self.t0), self.a), 0.0), 1 / self.p)
        return age, t.sub(r, d), d

    # ---- surfaces
    def group(self) -> bpy.types.ShaderNodeTree:
        if self._g:
            return self._g
        g = bl.shader_group("PEEL")
        _ = bl.plug(g, "Final", "NodeSocketShader")
        for n in ("Dark", "Keep", "Veil"):
            _ = setup(bl.plug(g, n, "NodeSocketFloat"), default_value=0.0)
        _ = bl.plug(g, "Shader", "NodeSocketShader", "OUTPUT")
        gi = g.nodes.new("NodeGroupInput")
        go = g.nodes.new("NodeGroupOutput")
        t = Writer(g)
        d1, d2, d3, _d4 = self.d
        ge = t.n("ShaderNodeNewGeometry")
        p = ge.outputs["Position"]
        nn = ge.outputs["Normal"]
        age, sm, d = self.nodes(t, p)
        vd = t.n("ShaderNodeCameraData").outputs["View Distance"]
        lp = t.n("ShaderNodeLightPath")
        see = t.m("MAXIMUM", lp.outputs["Is Camera Ray"], lp.outputs["Is Glossy Ray"])
        d0_ = t.v("LENGTH", t.v("MULTIPLY", t.v("SUBTRACT", p, xyz(self.c)), (1.0, 1.0, 0.0)))
        lam = t.v("DOT_PRODUCT", nn, xyz(Vector((-0.50, -0.52, 0.69)).normalized()))
        lam = t.add(0.5, t.mul(0.5, lam))
        ao = t.n("ShaderNodeAmbientOcclusion", samples=6)
        put(ao.inputs["Distance"], 2.4)
        occ = ao.outputs["AO"]
        hz = t.sub(1.0, t.m("EXPONENT", t.mul(-1 / 210.0, vd)))
        tone = t.mul(
            t.m("POWER", lam, 1.25), t.add(0.25, t.mul(0.75, occ)), t.sub(1.0, t.mul(0.80, gi.outputs["Dark"]))
        )
        # engraver's hatching: two families of parallel planes cut the form; their spacing doubles with distance, so
        # the drawing keeps its scale
        lod = t.m("LOGARITHM", t.m("MAXIMUM", t.mul(vd, 0.0075), 0.004), 2.0)
        l0 = t.m("FLOOR", lod)
        lf = t.sub(lod, l0)
        wv = t.mul(t.sub(t.noise(p, 0.9, 1.0), 0.5), 0.9)

        def fam(nv: Point, off: float) -> Socket:
            q = t.v("DOT_PRODUCT", p, nv)

            def lv(level: Socket) -> Socket:
                per = t.m("POWER", 2.0, level)
                x = t.add(t.m("DIVIDE", q, per), t.add(off, wv))
                return t.m("ABSOLUTE", t.sub(t.mul(2.0, t.m("FRACT", x)), 1.0))

            return t.lerp(t.ramp(lf, 0.35, 0.65), lv(l0), lv(t.add(l0, 1.0)))

        dk = t.sub(1.0, tone)
        h1 = t.ramp(
            x=fam((0.42, 0.36, 0.83), 0.0),
            a=t.sub(1.0, t.mul(1.02, t.ramp(dk, 0.38, 1.0, 0.0, 0.78, "LINEAR"))),
            b=t.sub(1.12, t.mul(1.02, t.ramp(dk, 0.38, 1.0, 0.0, 0.78, "LINEAR"))),
        )
        h2 = t.ramp(
            x=fam((-0.62, 0.30, 0.72), 0.3),
            a=t.sub(1.0, t.ramp(dk, 0.60, 1.0, 0.0, 0.66, "LINEAR")),
            b=t.sub(1.12, t.ramp(dk, 0.60, 1.0, 0.0, 0.66, "LINEAR")),
        )
        ink = t.m("MAXIMUM", t.mul(h1, t.ramp(dk, 0.38, 0.44)), t.mul(h2, t.ramp(dk, 0.60, 0.66)))
        ink = t.mul(ink, t.sub(1.0, t.mul(0.75, hz)), 0.90)
        cink = t.lerp(ink, PAPER, INKC, "RGBA")
        sh = t.mul(t.add(0.40, t.mul(0.60, lam)), t.add(0.42, t.mul(0.58, occ)))
        cclay = t.lerp(sh, (0.42, 0.355, 0.320), CLAYW, "RGBA")
        cclay = t.lerp(hz, cclay, PAPER, "RGBA")
        jag = t.mul(t.sub(t.noise(p, 1.7, 2.0), 0.5), 3.2)
        a2 = t.ramp(t.add(age, jag), d1 - 0.7, d1 + 0.7)
        col = t.lerp(a2, cink, cclay, "RGBA")
        ok_ = t.m("MAXIMUM", occ, t.mul(t.ramp(age, d2, d3 + 5.0), t.ramp(d0_, 1.0, 3.0)))
        col = t.lerp(
            f=t.mul(gi.outputs["Keep"], t.ramp(age, 1.0, d1)),
            a=col,
            b=t.lerp(t.m("POWER", ok_, 1.2), (0.66, 0.58, 0.54), PAPER, "RGBA"),
            kind="RGBA",
        )
        e = t.n("ShaderNodeEmission")
        t.set(e.inputs[0], col)
        t.set(e.inputs[1], t.lerp(see, 0.30, 1.0))
        on = t.m("GREATER_THAN", sm, 0.0)
        m1 = t.n("ShaderNodeMixShader")
        t.set(m1.inputs[0], on)
        t.set(m1.inputs[1], gi.outputs["Final"])
        t.set(m1.inputs[2], e.outputs[0])
        # the edge itself: a thin line of light, never thinner than three pixels
        bw = t.m("MAXIMUM", 0.10, t.mul(vd, 0.0045))
        band = t.mul(t.ramp(sm, t.mul(-0.6, bw), 0.0), t.ramp(sm, t.mul(0.4, bw), bw, 1.0, 0.0))
        glow = t.mul(t.ramp(sm, t.mul(-9.0, bw), 0.0), t.sub(1.0, on), 0.16)
        he = t.n("ShaderNodeEmission")
        put(he.inputs[0], (1.0, 0.62, 0.28, 1))
        t.set(he.inputs[1], t.mul(t.add(t.mul(band, 5.0), glow), t.lerp(see, 0.5, 1.0)))
        ad = t.n("ShaderNodeAddShader")
        t.set(ad.inputs[0], m1.outputs[0])
        t.set(ad.inputs[1], he.outputs[0])
        # wireframe: the surface thins to a film and is gone
        van = t.mul(t.ramp(t.add(age, jag), d2 - 0.6, d2 + 2.4, 0.0, 0.46), 1.0)
        van = t.m("MAXIMUM", van, t.ramp(self.let(t, d), -3.0, 5.0))
        van = t.m("MAXIMUM", t.mul(van, t.sub(1.0, gi.outputs["Keep"])), t.mul(gi.outputs["Veil"], t.sub(1.0, on)))
        tr = t.n("ShaderNodeBsdfTransparent")
        m2 = t.n("ShaderNodeMixShader")
        t.set(m2.inputs[0], van)
        t.set(m2.inputs[1], ad.outputs[0])
        t.set(m2.inputs[2], tr.outputs[0])
        t.set(go.inputs[0], m2.outputs[0])
        self._g = g
        return g

    def wrap(self, mat: bpy.types.Material, dark: float | None = None, keep: float = 0.0, veil: float = 0.0) -> None:
        """Put the wave between a finished material and its output. Works for any surface shader."""
        if not mat.node_tree or mat.name in self.done:
            return
        nt = mat.node_tree
        outs = [n for n in nt.nodes if n.type == "OUTPUT_MATERIAL"]
        o = bl.shown(nt) or next(iter(outs), None)
        if o is None:
            return
        surface = o.inputs["Surface"]
        own = bl.source(surface)
        if own is None and not veil:
            return
        b = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
        colour = b.inputs["Base Color"] if b else None
        if dark is None:
            dark = 0.0
            if colour and not colour.links:
                c = bl.vector(colour)
                dark = float(np.interp(0.2 * c[0] + 0.7 * c[1] + 0.1 * c[2], [0.02, 0.25], [1.0, 0.0]))
            if any(k in mat.name.lower() for k in ("black", "lead", "bk", "text")):
                dark = 1.0
        g = setup(nt.nodes.new("ShaderNodeGroup"), node_tree=self.group())
        put(g.inputs["Dark"], dark)
        # painted things keep their pattern as ink tone
        if colour and (painted := bl.source(colour)) and dark < 1.0:
            t = Writer(nt)
            t.shader = True
            bw = t.n("ShaderNodeRGBToBW")
            t.set(bw.inputs[0], painted)
            t.set(g.inputs["Dark"], t.ramp(bw.outputs[0], 0.03, 0.42, 1.0, 0.0, "LINEAR"))
        put(g.inputs["Keep"], keep)
        put(g.inputs["Veil"], veil)
        if own:
            if not veil:
                self.links.append(_Wire(mat, surface, own, g.outputs[0]))
                self.calm = None
            _ = nt.links.new(own, g.inputs["Final"])
        _ = nt.links.new(g.outputs[0], surface)
        self.done.append(mat.name)
        material_cycles(mat).emission_sampling = "NONE"

    def wrap_all(self, objs: Sequence[bpy.types.Object], ground: Sequence[bpy.types.Object] = ()) -> None:
        gm = {m.name for o in ground for m in mesh(o).materials if m}
        for o in objs:
            if o.type != "MESH":
                continue
            for m in mesh(o).materials:
                if m:
                    self.wrap(m, keep=1.0 if m.name in gm else 0.0)

    def air(self, objs: Sequence[bpy.types.Object], soft: float = 7.0) -> None:
        """every haze (any volume shader) is swept away by the front. Cycles asks the air for its density at hundreds
        of places along every ray, and the edge of the wave takes three noises to work out. But where the wave has
        surely not been yet, and where it has surely passed, a bare distance tells it;
        a Mix Shader whose factor is exactly 0 or 1 leaves out the other branch with everything that hangs on it. The
        same density at every place, so the same picture (64 dB), in half the time"""
        for o in objs:
            for mat in mesh(o).materials if o.type == "MESH" else ():
                if mat is None or (nt := mat.node_tree) is None:
                    continue
                out = next((n for n in nt.nodes if n.type == "OUTPUT_MATERIAL"), None)
                if out is None or (own := bl.source(out.inputs["Volume"])) is None or "air " + mat.name in self.done:
                    continue
                t = Writer(nt)
                t.shader = True
                p = t.n("ShaderNodeNewGeometry").outputs["Position"]
                age, _sm, _d = self.nodes(t, p)
                mx = t.n("ShaderNodeMixShader")
                t.set(mx.inputs[0], t.ramp(age, -1.5, soft, 1.0, 0.0))
                _ = nt.links.new(own, mx.inputs[2])
                top = mx
                if _lean.on("air"):
                    q = t.v("MULTIPLY", t.v("SUBTRACT", p, xyz(self.c)), (1.0, 1.0, self.kz))
                    d2 = t.v("DOT_PRODUCT", q, q)
                    w = sum(self.wob) * 1.1 + 0.5  # how far the edge can stray from its circle (nodes(): two noises)

                    def far(late: float, off: float) -> Socket:
                        v = t.n("ShaderNodeValue")
                        bl.driver(
                            owner=v.outputs[0], path="default_value"
                        ).expression = f"max(0,max(0,(frame-{self.t0 + late})/{self.a})**{1 / self.p:.6f}+{off:.3f})**2"
                        return v.outputs[0]  # radius of the wave, squared: one number per picture

                    gone = t.n("ShaderNodeMixShader")
                    t.set(gone.inputs[0], t.m("LESS_THAN", d2, far(soft, -w)))
                    _ = nt.links.new(mx.outputs[0], gone.inputs[1])
                    top = t.n("ShaderNodeMixShader")
                    t.set(top.inputs[0], t.m("GREATER_THAN", d2, far(-1.5, w)))
                    _ = nt.links.new(gone.outputs[0], top.inputs[1])
                    # its own copy of the closures: one that is used in both branches would drag the noises into both
                    _ = nt.links.new(self.again(nt, own), top.inputs[2])
                    still = t.n("ShaderNodeMixShader")
                    t.set(still.inputs[0], t.m("LESS_THAN", t.v("LENGTH", p), 1e7))
                    _ = nt.links.new(own, still.inputs[2])
                    self.links.append(_Wire(mat, out.inputs["Volume"], still.outputs[0], top.outputs[0]))
                    # before the wave starts: the same air everywhere, but still asked place by place, or Cycles would
                    # take another way through it (other noise, holes in the depth)
                    self.calm = None
                _ = nt.links.new(top.outputs[0], out.inputs["Volume"])
                self.done.append("air " + mat.name)

    @staticmethod
    def again(nt: bpy.types.ShaderNodeTree, sock: Socket, ones: float = 1 + 2.4e-7) -> Socket:
        """a second copy of the closures behind this socket (what feeds their numbers and colours is shared). ones:
        the last digit of a constant differs, or Cycles would melt the two copies into one again"""
        done: dict[int, bpy.types.Node] = {}

        def copy(o: Socket) -> Socket:
            n = bl.node_of(o)
            if n.as_pointer() not in done:
                q = done[n.as_pointer()] = nt.nodes.new(n.bl_idname)
                for a, b in zip(n.inputs, q.inputs):
                    if x := bl.source(a):
                        _ = nt.links.new(copy(x) if a.type == "SHADER" else x, b)
                    elif a.type == "RGBA":
                        put(b, tuple(v * ones for v in bl.vector(a)))
                    elif a.type == "VALUE" and a.name != "Anisotropy":
                        put(b, bl.number(a) * ones)
                    elif a.type != "SHADER":
                        put(b, bl.value(a))
            return done[n.as_pointer()].outputs[[x.identifier for x in n.outputs].index(o.identifier)]

        return copy(sock)

    def shell(
        self,
        x: float = 62.0,
        z: float = 92.0,
        y0: float = 60.0,
        y1: float = 268.0,
        lead: float = 0.52,
        name: str = "PEEL_SHELL",
    ) -> bpy.types.Object:
        """Paper sky: a tunnel round the set that is not there until the front has reached it, then ivory for ever.
        lead<1: the sky turns white earlier than its distance says."""
        n, m = 40, 52
        vs: list[Point] = []
        fs: list[tuple[int, ...]] = []
        for j in range(m + 1):
            y = y0 + (y1 - y0) * j / m
            for i in range(n + 1):
                a = math.pi * i / n
                vs.append((x * math.cos(a), y, z * math.sin(a) - 0.6))
        for j in range(m):
            for i in range(n):
                b = j * (n + 1) + i
                fs.append((b, b + 1, b + n + 2, b + n + 1))
        c = len(vs)
        vs.append((0, y1 + 14, -0.6))
        fs += [(m * (n + 1) + i, m * (n + 1) + i + 1, c) for i in range(n)]
        me = bpy.data.meshes.new(name)
        me.from_pydata(vs, [], fs)
        mt, t, o = smat(name)
        p_ = t.pos()
        near = t.v("ADD", xyz(self.c), t.v("SCALE", t.v("SUBTRACT", p_, xyz(self.c)), scale=lead))
        _age, sm, _d = self.nodes(t, near)
        lp = t.n("ShaderNodeLightPath")
        see = t.m("MAXIMUM", lp.outputs["Is Camera Ray"], lp.outputs["Is Glossy Ray"])
        e = t.n("ShaderNodeEmission")
        put(e.inputs[0], (*PAPER, 1))
        t.set(e.inputs[1], t.lerp(see, 0.35, 1.0))
        tr = t.n("ShaderNodeBsdfTransparent")
        mx = t.n("ShaderNodeMixShader")
        t.set(mx.inputs[0], t.ramp(t.add(sm, t.mul(6.0, t.sub(t.noise(p_, 0.05, 4.0), 0.5))), 0.0, 9.0))
        t.set(mx.inputs[1], tr.outputs[0])
        t.set(mx.inputs[2], e.outputs[0])
        t.set(o.inputs["Surface"], mx.outputs[0])
        material_cycles(mt).emission_sampling = "NONE"
        me.materials.append(mt)
        o = bpy.data.objects.new(name, me)
        scene().collection.objects.link(o)
        return o

    # ---- lines and points
    def _out(self, t: Writer, d: Socket, z: Socket, h: Socket) -> Socket:
        # frame at which height z of a stroke is erased
        return t.add(
            a=self.out[0],
            b=t.add(t.mul(d, self.out[1]), t.mul(self.out[2], t.sub(1.0, t.m("DIVIDE", z, t.m("MAXIMUM", h, 1.0))))),
        )

    def lines(
        self,
        ps: F32,
        kind: F32,
        ax: F32,
        w: tuple[float, float] = (1.9, 1.0),
        name: str = "PEEL_LINES",
        seg: float = 2.4,
        fade: tuple[float, float] = (18.0, 150.0),
        fall: float = 6.0,
    ) -> bpy.types.Object:
        """ax: x,y of the upright axis a line belongs to and the height of that upright thing (0 = none). Lines
        without an axis let go and fall as little sticks."""
        ls = np.linalg.norm(ps[:, 1] - ps[:, 0], axis=1)
        n = np.clip(np.ceil(ls / seg).astype(int), 1, 12)
        i = np.repeat(np.arange(len(ps)), n)
        st = np.repeat(np.cumsum(n) - n, n)
        k = np.arange(len(i)) - st
        a = (k / n[i])[:, None]
        b = ((k + 1) / n[i])[:, None]
        a_all = ps[i, 0] * (1 - a) + ps[i, 1] * a
        bs = ps[i, 0] * (1 - b) + ps[i, 1] * b
        qs = np.stack([a_all, bs], 1).reshape(-1, 3)
        m = len(i)
        rng = np.random.default_rng(5)
        mid = np.repeat((a_all + bs) / 2, 2, 0)
        o = curves_obj(
            name=name,
            ps=qs,
            sizes=np.full(m, 2),
            attrs={
                "kind": (np.repeat(kind[i], 2), "POINT"),
                "ax": (np.repeat(ax[i], 2, 0), "POINT"),
                "mid": (mid, "POINT"),
                "r3": (np.repeat(rng.random((m, 3)), 2, 0), "POINT"),
            },
            mat=self.line_mat(fade),
        )
        g, t, gi, go = gtree(name + "_gn")
        _d1, d2, _d3, _d4 = self.d
        p0 = t.pos()
        mi = t.attr("mid", "FLOAT_VECTOR")
        age, _sm, d = self.nodes(t, mi)
        kd = t.attr("kind")
        axx, axy, h = t.sep(t.attr("ax", "FLOAT_VECTOR"))
        has = t.m("GREATER_THAN", h, 0.5)
        x, y, z = t.sep(p0)
        r1, r2, r3 = t.sep(t.attr("r3", "FLOAT_VECTOR"))
        free = self.let(t, d)
        q = t.mul(t.ramp(t.add(free, t.mul(z, -0.03)), -2.0, 8.0), has)
        q = t.m("POWER", q, 1.5)
        pc_ = t.xyz(t.lerp(q, x, axx), t.lerp(q, y, axy), z)
        rel = t.sub(free, t.mul(6.0, r1))
        tau = t.mul(t.m("MAXIMUM", rel, 0.0), 1 / 24.0)
        go_ = t.lerp(has, t.ramp(rel, 0.0, 15.0), t.ramp(q, 0.86, 1.0))
        an = t.mul(tau, t.add(-3.0, t.mul(6.0, r2)))
        vr = t.n("ShaderNodeVectorRotate", rotation_type="AXIS_ANGLE")
        t.set(vr.inputs["Vector"], t.v("SCALE", t.v("SUBTRACT", p0, mi), scale=t.sub(1.0, t.mul(0.8, go_))))
        t.set(vr.inputs["Axis"], t.xyz(t.sub(r2, 0.5), t.sub(r3, 0.5), 0.1))
        t.set(vr.inputs["Angle"], an)
        drop = t.mul(-fall, t.add(0.4, r3), t.sub(tau, t.mul(0.40, t.sub(1.0, t.m("EXPONENT", t.mul(-2.5, tau))))))
        pf = t.v(
            op="ADD",
            a=t.v("ADD", mi, vr.outputs[0]),
            b=t.xyz(t.mul(0.8, t.m("SINE", t.mul(tau, t.add(2.0, t.mul(3.0, r2)))), t.sub(r1, 0.5)), 0.0, drop),
        )
        np_ = t.lerp(has, pf, pc_, "VECTOR")
        pulse = t.m(
            op="EXPONENT",
            a=t.mul(
                -1.0,
                t.m(
                    op="POWER",
                    a=t.m(
                        op="DIVIDE",
                        a=t.sub(d, t.mul(self.pulse[1], t.sub(t.frame(), self.pulse[0]))),
                        b=t.add(2.0, t.mul(0.10, d)),
                    ),
                    b=2.0,
                ),
            ),
        )
        pulse = t.mul(pulse, t.m("GREATER_THAN", t.frame(), self.pulse[0] - 0.5))
        geo = t.store(gi, "age", age)
        geo = t.store(geo, "gone", go_)
        geo = t.store(geo, "q", q)
        geo = t.store(geo, "pulse", pulse)
        dl = t.n("GeometryNodeDeleteGeometry", domain="CURVE")
        t.set(dl.inputs[0], geo)
        bad = t.m("MAXIMUM", t.m("LESS_THAN", age, t.lerp(kd, -1.0, d2 - 1.0)), t.m("GREATER_THAN", go_, 0.99))
        cp = t.n("FunctionNodeCompare", data_type="FLOAT", operation="GREATER_THAN")
        t.set(cp.inputs[0], bad)
        put(cp.inputs[1], 0.5)
        t.set(dl.inputs[1], cp.outputs[0])
        sp = t.n("GeometryNodeSetPosition")
        t.set(sp.inputs["Geometry"], dl.outputs[0])
        t.set(sp.inputs["Position"], np_)
        r = t.mul(0.5, t.lerp(t.attr("kind"), w[0], w[1]), self._one(t, 0.62), t.sub(1.0, t.mul(0.8, t.attr("gone"))))
        r = t.mul(r, t.add(1.0, t.mul(0.8, t.attr("pulse"))))
        sr = t.n("GeometryNodeSetCurveRadius")
        t.set(sr.inputs[0], sp.outputs[0])
        t.set(sr.inputs["Radius"], r)
        t.set(go, sr.outputs[0])
        _ = gmod(o, g)
        say("PEEL lines", m)
        return o

    @staticmethod
    def _one(t: Writer, pw: float, ref: float = 30.0) -> Socket:
        c, px = t.cam()
        # pixel size at this point, with a little perspective left
        return t.mul(px, t.mul(t.m("POWER", t.m("DIVIDE", t.v("DISTANCE", t.pos(), c), ref), pw), ref))

    def line_mat(self, fade: tuple[float, float]) -> bpy.types.Material:
        # the pulse is weight, not colour: only she has colour
        d1, d2, _d3, _d4 = self.d
        m, t, o = smat("PEEL_LINEM")
        age = t.attr("age")
        kd = t.attr("kind")
        q = t.attr("q")
        vd = t.n("ShaderNodeCameraData").outputs["View Distance"]
        far = t.ramp(vd, fade[0], fade[1], 1.0, 0.22)
        a0 = t.mul(
            t.ramp(age, -0.5, 1.5),
            t.sub(1.0, t.mul(0.80, t.ramp(age, d1 - 1.0, d1 + 1.5), t.ramp(age, d2 - 1.5, d2 + 1.0, 1.0, 0.0))),
        )
        a1 = t.mul(t.ramp(age, d2 - 1.0, d2 + 2.0), 0.62)
        al = t.mul(t.lerp(kd, a0, a1), far, t.lerp(q, 1.0, 0.10), t.sub(1.0, t.m("POWER", t.attr("gone"), 2.0)))
        pu = t.attr("pulse")
        e = t.n("ShaderNodeEmission")
        put(e.inputs[0], (*INKC, 1))
        al = t.m("MINIMUM", t.mul(al, t.add(1.0, t.mul(1.1, pu))), 1.0)
        tr = t.n("ShaderNodeBsdfTransparent")
        mx = t.n("ShaderNodeMixShader")
        t.set(mx.inputs[0], al)
        t.set(mx.inputs[1], tr.outputs[0])
        t.set(mx.inputs[2], e.outputs[0])
        t.set(o.inputs["Surface"], mx.outputs[0])
        return m

    def strokes(
        self, axes: Sequence[Point], w: float = 3.4, name: str = "PEEL_STROKES", nseg: int = 64
    ) -> bpy.types.Object:
        """One clean upright stroke for every upright thing: axes [(x,y,height)]. It grows out of the collapsing
        lines, stands, and is erased from the top."""
        ps: list[F64] = []
        a_all: list[F64] = []
        for x, y, h in axes:
            zs = np.linspace(0, h, nseg + 1)
            ps.append(np.stack([np.full(nseg + 1, x), np.full(nseg + 1, y), zs], 1))
            a_all.append(np.tile((x, y, h), (nseg + 1, 1)))
        o = curves_obj(
            name=name,
            ps=np.concatenate(ps),
            sizes=[nseg + 1] * len(axes),
            attrs={"ax": (np.concatenate(a_all), "POINT")},
            mat=flat_mat("PEEL_STROKEM", INKC),
        )
        g, t, gi, go = gtree(name + "_gn")
        p0 = t.pos()
        x, y, z = t.sep(p0)
        _, _, h = t.sep(t.attr("ax", "FLOAT_VECTOR"))
        _age, _sm, d = self.nodes(t, t.xyz(x, y, t.mul(z, 0.5)))
        q = t.ramp(t.add(self.let(t, d), t.mul(z, -0.03)), 2.0, 8.5)
        left = t.sub(self._out(t, d, z, h), t.frame())
        live = t.ramp(left, 0.0, 1.5)
        thin = t.add(0.35, t.mul(0.65, t.ramp(left, 0.0, 7.0)))
        sr = t.n("GeometryNodeSetCurveRadius")
        t.set(sr.inputs[0], gi)
        t.set(sr.inputs["Radius"], t.mul(0.5 * w, self._one(t, 0.70), q, live, thin))
        t.set(go, sr.outputs[0])
        _ = gmod(o, g)
        return o

    def points(
        self,
        ps: F32,
        kind: F32,
        ax: F32,
        n: int = 120000,
        size: float = 2.5,
        life: float = 24.0,
        fall: float = 7.5,
        seed: int = 3,
        name: str = "PEEL_POINTS",
    ) -> bpy.types.Object:
        """Points that let go of the lines and drift down like petals. n: how many, fall: metres per second."""
        rng = np.random.default_rng(seed)
        ls = np.linalg.norm(ps[:, 1] - ps[:, 0], axis=1) + 0.02
        w = ls * np.where(kind > 0.5, 0.6, 1.0) * np.where(ax[:, 2] > 0.5, 0.55, 1.0)
        i = rng.choice(len(ps), n, p=w / w.sum())
        u = rng.random((n, 1))
        q = ps[i, 0] * (1 - u) + ps[i, 1] * u
        pc = bpy.data.pointclouds.new(name)
        pc.resize(n)
        bl.fill(pc.points, "co", q.astype("f4").ravel())
        for k, a in (("ax", ax[i]), ("r3", rng.random((n, 3)))):
            bl.layer(pc, k, "FLOAT_VECTOR", "POINT").data.foreach_set("vector", a.astype("f4").ravel())
        sizes = (0.45 + 0.55 * rng.random(n) + 1.3 * rng.random(n) ** 14).astype("f4")
        bl.layer(pc, "sz", "FLOAT", "POINT").data.foreach_set("value", sizes)
        o = bpy.data.objects.new(name, pc)
        scene().collection.objects.link(o)
        g, t, gi, go = gtree(name + "_gn")
        p0 = t.pos()
        _age, _sm, d = self.nodes(t, p0)
        axx, axy, h = t.sep(t.attr("ax", "FLOAT_VECTOR"))
        has = t.m("GREATER_THAN", h, 0.5)
        r1, r2, r3 = t.sep(t.attr("r3", "FLOAT_VECTOR"))
        x, y, z = t.sep(p0)
        f = t.frame()
        rel_l = t.sub(self.let(t, d), t.mul(9.0, r1))
        dax = t.v("LENGTH", t.v("MULTIPLY", t.v("SUBTRACT", t.xyz(axx, axy, 0.0), xyz(self.c)), (1.0, 1.0, 0.0)))
        rel = t.lerp(has, rel_l, t.sub(f, t.add(self._out(t, dax, z, h), t.mul(3.0, r1))))
        tau = t.mul(t.m("MAXIMUM", rel, 0.0), 1 / 24.0)
        x0 = t.lerp(has, x, t.add(axx, t.mul(0.10, t.sub(r2, 0.5))))
        y0 = t.lerp(has, y, t.add(axy, t.mul(0.10, t.sub(r3, 0.5))))
        amp = t.mul(t.m("MINIMUM", t.mul(tau, 1.4), 1.0), t.add(0.35, t.mul(1.3, r3)))
        ph = t.mul(6.283, r2)
        fr = t.add(2.4, t.mul(2.6, r1))
        drop = t.mul(
            -fall, t.add(0.55, t.mul(0.9, r2)), t.sub(tau, t.mul(0.42, t.sub(1.0, t.m("EXPONENT", t.mul(-2.4, tau)))))
        )
        sx = t.mul(amp, t.m("SINE", t.add(ph, t.mul(fr, tau))))
        sy = t.mul(amp, t.m("COSINE", t.add(ph, t.mul(fr, 0.83, tau))))
        nz = t.v(
            op="SCALE",
            a=t.v("SUBTRACT", t.n("ShaderNodeTexNoise", Scale=0.11).outputs["Color"], (0.5, 0.5, 0.5)),
            scale=t.mul(tau, 5.0),
        )
        np_ = t.v(
            op="ADD",
            a=t.xyz(t.add(x0, sx), t.add(y0, sy), t.m("MAXIMUM", t.add(z, drop), 0.02)),
            b=t.v("MULTIPLY", nz, (1.0, 1.0, 0.35)),
        )
        lf = t.mul(life, t.add(0.6, t.mul(0.4, r3)))
        vis = t.mul(t.ramp(rel, -0.5, 1.5), t.ramp(rel, t.mul(lf, 0.4), lf, 1.0, 0.0))
        geo = t.store(gi, "vis", vis)
        dl = t.n("GeometryNodeDeleteGeometry", domain="POINT")
        t.set(dl.inputs[0], geo)
        cp = t.n("FunctionNodeCompare", data_type="FLOAT", operation="LESS_THAN")
        t.set(cp.inputs[0], vis)
        put(cp.inputs[1], 0.01)
        t.set(dl.inputs[1], cp.outputs[0])
        sp = t.n("GeometryNodeSetPosition")
        t.set(sp.inputs["Geometry"], dl.outputs[0])
        t.set(sp.inputs["Position"], np_)
        sr = t.n("GeometryNodeSetPointRadius")
        t.set(sr.inputs[0], sp.outputs[0])
        t.set(sr.inputs["Radius"], t.mul(0.5 * size, self._one(t, 0.75, 60.0), t.attr("sz"), t.attr("vis")))
        sm_ = t.n("GeometryNodeSetMaterial")
        t.set(sm_.inputs[0], sr.outputs[0])
        put(sm_.inputs["Material"], self.point_mat())
        t.set(go, sm_.outputs[0])
        _ = gmod(o, g)
        return o

    def point_mat(self) -> bpy.types.Material:
        m, t, o = smat("PEEL_POINTM")
        e = t.n("ShaderNodeEmission")
        t.set(e.inputs[0], t.lerp(t.attr("vis"), (0.55, 0.46, 0.42), (0.10, 0.070, 0.060), "RGBA"))
        t.set(o.inputs["Surface"], e.outputs[0])
        return m
