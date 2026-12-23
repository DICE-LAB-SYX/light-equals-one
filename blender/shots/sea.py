from __future__ import annotations

from collections.abc import Callable, Iterator, MutableSequence, Sequence
import contextlib
import functools
import glob
import hashlib
import inspect
import math
import os
from pathlib import Path
import shutil
import time
import traceback
from types import TracebackType
from typing import TYPE_CHECKING, Final, Literal, NamedTuple, TypeGuard, cast, final
import zlib

from blender.lib import cast as _cast
from blender.lib.kit import RAYLEN, SUN_N
from blender.lib.opus_lib import box, new_mat, obj
from blender.lib.shot import R
from common import bl
from common.bl import Animated, Setting, driver, mesh, number, put, setup, tree, vector
from common.kinds import F32, F64, U8, Point, Row, Vec, xyz
from common.say import say

import bmesh
import bpy
from mathutils import Vector
import numpy as np

if TYPE_CHECKING:
    from blender.lib.shot import Shot
    from char.lib.acting import FaceTrack, FaceValue
    from char.lib.anim import Actor
    from char.lib.dyn import Air
    from char.lib.gain import Gains

type Number = float | X
# a number, or a point, a direction or a colour in numbers or as a socket
type Term = Number | tuple[float, ...]
type Interp = Literal["CONSTANT", "LINEAR", "BEZIER"]
# what the sea asks at a place of its surface: (g, x, y, frame) -> 0..1 or metres
type Place = Callable[[G, X, X, X], X]
# waves of their own on the sea: (g, x, y, frame) -> (slope along x, slope along y, light)
type Rings = Callable[[G, X, X, X], tuple[X, X, X]]
# light at a point of the plane in which the great light stands: (g, x, z) -> radiance
type Glow = Callable[[G, X, X], X]
# values over the film: keys (frame, value) that hold until the next one, or a formula
type Switch = Sequence[tuple[float, float]] | Callable[[G], X]
# where the lens is at a frame: place, yaw, horizon, focal length
type View = tuple[Row, float, float, float]

# only for trying an unfinished model: folder that contains char/claude.blend
if trial := os.environ.get("OPENING_CAST"):
    _ = os.environ.setdefault("CLAUDE_BLEND", trial + "/char/claude.blend")
WARM: Final[tuple[float, float, float]] = (1.0, 0.905, 0.79)  # the one light of act 1
WARM_DEEP: Final[tuple[float, float, float]] = (1.0, 0.80, 0.62)  # the same light after a long way through mist
GRAV: Final[float] = 9.81

# ------------------------------------------------------------------ expression layer
def _single(b: Term) -> TypeGuard[Number]:
    """Tell a number from a vector."""
    return not b.v if isinstance(b, X) else not isinstance(b, tuple)

def _size(sock: bpy.types.NodeSocket) -> int:
    """How many numbers a socket holds, 0 for a single one."""
    return len(vector(sock)) if sock.type in ("VECTOR", "RGBA") else 0

@final
class X:
    """A float or vector socket of a node tree with arithmetic."""

    __slots__ = ("g", "s", "v")

    def __init__(self, g: G, s: bpy.types.NodeSocket, v: bool = False) -> None:
        self.g: G = g
        self.s: bpy.types.NodeSocket = s
        self.v: bool = v

    def _b(self, op: str, b: Term, rev: bool = False) -> X:
        g = self.g
        if _single(b):
            if not self.v:
                return g.m(op, b, self) if rev else g.m(op, self, b)
            if op == "MULTIPLY":
                return g.v("SCALE", self, scale=b)
        elif op == "MULTIPLY" and not self.v:
            return g.v("SCALE", b, scale=self)
        return g.v(op, b, self) if rev else g.v(op, self, b)

    def __add__(self, b: Term) -> X:
        return self._b("ADD", b)

    def __radd__(self, b: Term) -> X:
        return self._b("ADD", b)

    def __sub__(self, b: Term) -> X:
        return self._b("SUBTRACT", b)

    def __rsub__(self, b: Term) -> X:
        return self._b("SUBTRACT", b, True)

    def __mul__(self, b: Term) -> X:
        return self._b("MULTIPLY", b)

    def __rmul__(self, b: Term) -> X:
        return self._b("MULTIPLY", b)

    def __truediv__(self, b: Term) -> X:
        if self.v and not isinstance(b, (X, tuple)):
            return self.g.v("SCALE", self, scale=1.0 / b)
        return self._b("DIVIDE", b)

    def __rtruediv__(self, b: Term) -> X:
        return self._b("DIVIDE", b, True)

    def __neg__(self) -> X:
        return self * -1.0

    def __pow__(self, b: Number) -> X:
        return self.g.m("POWER", self, b)

def plus(a: X | None, b: X) -> X:
    """Go on with a sum that begins with nothing."""
    return b if a is None else a + b

@final
class G:
    """Builder on a shader or geometry node tree."""

    def __init__(self, nt: bpy.types.GeometryNodeTree | bpy.types.ShaderNodeTree) -> None:
        self.nt: bpy.types.GeometryNodeTree | bpy.types.ShaderNodeTree = nt
        self._t: X | None = None
        self._path: bpy.types.Node | None = None
        self._c: dict[str, X] = {}

    def n(self, t: str, **kw: Setting) -> bpy.types.Node:
        return setup(self.nt.nodes.new(t), **kw)

    def put(self, x: Term, sock: bpy.types.NodeSocket) -> None:
        if isinstance(x, X):
            _ = self.nt.links.new(x.s, sock)
            return
        size = _size(sock)
        if isinstance(x, tuple):
            d = tuple(map(float, x))
            put(sock, d if len(d) == size else (*d, 1.0)[:size])
        elif size:
            put(sock, (float(x),) * 3 + ((1.0,) if size == 4 else ()))
        else:
            put(sock, float(x))

    def m(self, op: str, *a: Number, clamp: bool = False) -> X:
        n = self.n("ShaderNodeMath", operation=op, use_clamp=clamp)
        for i, x in enumerate(a):
            self.put(x, n.inputs[i])
        return X(self, n.outputs[0])

    def v(self, op: str, *a: Term, scale: Number | None = None) -> X:
        n = self.n("ShaderNodeVectorMath", operation=op)
        for i, x in enumerate(a):
            self.put(x, n.inputs[i])
        if scale is not None:
            self.put(scale, n.inputs["Scale"])
        sc = op in ("DOT_PRODUCT", "LENGTH", "DISTANCE")
        return X(self, n.outputs[1 if sc else 0], not sc)

    # scalars
    def sin(self, x: Number) -> X:
        return self.m("SINE", x)

    def cos(self, x: Number) -> X:
        return self.m("COSINE", x)

    def exp(self, x: Number) -> X:
        return self.m("EXPONENT", x)

    def sqrt(self, x: Number) -> X:
        return self.m("SQRT", x)

    def abs(self, x: Number) -> X:
        return self.m("ABSOLUTE", x)

    def min(self, a: Number, b: Number) -> X:
        return self.m("MINIMUM", a, b)

    def max(self, a: Number, b: Number) -> X:
        return self.m("MAXIMUM", a, b)

    def clamp(self, x: Number) -> X:
        return self.m("ADD", x, 0.0, clamp=True)

    def gt(self, a: Number, b: Number) -> X:
        return self.m("GREATER_THAN", a, b)

    def lt(self, a: Number, b: Number) -> X:
        return self.m("LESS_THAN", a, b)

    def fract(self, x: Number) -> X:
        return self.m("FRACT", x)

    def floor(self, x: Number) -> X:
        return self.m("FLOOR", x)

    def atan2(self, a: Number, b: Number) -> X:
        return self.m("ARCTAN2", a, b)

    def gauss(self, x: X, w: Number) -> X:
        u = x / w
        return self.exp(u * u * -1.0)

    def smooth(
        self, x: Number, a: Number, b: Number, lo: Number = 0.0, hi: Number = 1.0, kind: str = "SMOOTHSTEP"
    ) -> X:
        n = self.n("ShaderNodeMapRange", interpolation_type=kind)
        for k, s in ((x, "Value"), (a, "From Min"), (b, "From Max"), (lo, "To Min"), (hi, "To Max")):
            self.put(k, n.inputs[s])
        return X(self, n.outputs[0])

    def line(self, x: Number, a: Number, b: Number, lo: Number = 0.0, hi: Number = 1.0) -> X:
        return self.smooth(x, a, b, lo, hi, "LINEAR")

    def mix(self, a: Number, b: Number, t: X) -> X:
        return a + (b - a) * t

    def mixc(self, a: Term, b: Term, t: Number) -> X:
        n = self.n("ShaderNodeMix", data_type="RGBA")
        self.put(t, n.inputs[0])
        self.put(a, n.inputs[6])
        self.put(b, n.inputs[7])
        return X(self, n.outputs[2], True)

    # vectors
    def xyz(self, x: Number = 0.0, y: Number = 0.0, z: Number = 0.0) -> X:
        n = self.n("ShaderNodeCombineXYZ")
        for i, a in enumerate((x, y, z)):
            self.put(a, n.inputs[i])
        return X(self, n.outputs[0], True)

    def sep(self, v: Term) -> tuple[X, X, X]:
        n = self.n("ShaderNodeSeparateXYZ")
        self.put(v, n.inputs[0])
        x, y, z = (X(self, o) for o in n.outputs)
        return x, y, z

    def dot(self, a: Term, b: Term) -> X:
        return self.v("DOT_PRODUCT", a, b)

    def length(self, a: Term) -> X:
        return self.v("LENGTH", a)

    def norm(self, a: Term) -> X:
        return self.v("NORMALIZE", a)

    def noise(
        self,
        p: Term,
        scale: Number = 1.0,
        detail: float = 4,
        rough: float = 0.55,
        w: Number | None = None,
        dist: float = 0.0,
        lac: float = 2.0,
        color: bool = False,
    ) -> X:
        n = self.n("ShaderNodeTexNoise", noise_dimensions="4D" if w is not None else "3D")
        self.put(p, n.inputs["Vector"])
        if w is not None:
            self.put(w, n.inputs["W"])
        for k, x in (
            ("Scale", scale),
            ("Detail", detail),
            ("Roughness", rough),
            ("Distortion", dist),
            ("Lacunarity", lac),
        ):
            self.put(x, n.inputs[k])
        return X(self, n.outputs[1 if color else 0], color)

    def tex(self, im: bpy.types.Image, u: Number, v: Number, ext: str = "CLIP", interp: str = "Linear") -> tuple[X, X]:
        """data image -> (red, green)"""
        n = self.n("ShaderNodeTexImage", extension=ext, interpolation=interp, image=im)
        self.put(self.xyz(u, v, 0.0), n.inputs[0])
        s = self.n("ShaderNodeSeparateColor")
        _ = self.nt.links.new(n.outputs[0], s.inputs[0])
        return X(self, s.outputs[0]), X(self, s.outputs[1])

    # inputs
    @property
    def frame(self) -> X:
        """film frame"""
        if self._t is None:
            n = self.n("ShaderNodeValue")
            n.label = "frame"
            driver(n.outputs[0], "default_value").expression = "frame"
            self._t = X(self, n.outputs[0])
        return self._t

    def position(self) -> X:
        return self.once("P", lambda: X(self, self.n("ShaderNodeNewGeometry").outputs["Position"], True))

    def once(self, k: str, f: Callable[[], X]) -> X:
        """Build a value the first time it is asked for under this name; formulas of one tree share it."""
        if k not in self._c:
            self._c[k] = f()
        return self._c[k]

    def keyed(self, keys: Sequence[tuple[float, float]], interp: Interp = "LINEAR", name: str = "key") -> X:
        """Value animated by [(frame,value),...]"""
        n = self.n("ShaderNodeValue")
        n.label = name
        s = n.outputs[0]
        for f, v in keys:
            put(s, float(v))
            _ = s.keyframe_insert("default_value", frame=f)
        for k in fcurve(self.nt, s.path_from_id("default_value")).keyframe_points:
            k.interpolation = interp
        return X(self, s)

    def switched(self, on: Switch, name: str = "key") -> X:
        """Value that jumps from key to key, or whatever a formula makes of it."""
        return on(self) if callable(on) else self.keyed(on, "CONSTANT", name)

    def curve(self, fn: Callable[[float], float], f0: float, f1: float, step: float = 1, name: str = "curve") -> X:
        return self.keyed([(f, fn(f)) for f in frange(f0, f1, step)], name=name)

    def _lightpath(self, name: str) -> X:
        if self._path is None:
            self._path = self.n("ShaderNodeLightPath")
        return X(self, self._path.outputs[name])

    def lightpath(self, name: str) -> X:
        return self.once("LP" + name, lambda: self._lightpath(name))

    def camdist(self) -> X:
        return self.once("CD", lambda: X(self, self.n("ShaderNodeCameraData").outputs["View Distance"]))

    # shaders
    def emission(self, color: Term, strength: Number) -> bpy.types.NodeSocket:
        n = self.n("ShaderNodeEmission")
        self.put(color, n.inputs[0])
        self.put(strength, n.inputs[1])
        return n.outputs[0]

    def add(self, a: bpy.types.NodeSocket, b: bpy.types.NodeSocket) -> bpy.types.NodeSocket:
        n = self.n("ShaderNodeAddShader")
        _ = self.nt.links.new(a, n.inputs[0])
        _ = self.nt.links.new(b, n.inputs[1])
        return n.outputs[0]

    def mixs(self, a: bpy.types.NodeSocket, b: bpy.types.NodeSocket, t: Number) -> bpy.types.NodeSocket:
        n = self.n("ShaderNodeMixShader")
        self.put(t, n.inputs[0])
        _ = self.nt.links.new(a, n.inputs[1])
        _ = self.nt.links.new(b, n.inputs[2])
        return n.outputs[0]

    def clear(self, k: Number = 1.0) -> bpy.types.NodeSocket:
        n = self.n("ShaderNodeBsdfTransparent")
        self.put(k if isinstance(k, X) else (k, k, k, 1), n.inputs[0])
        return n.outputs[0]

def frange(a: float, b: float, s: float = 1) -> Iterator[float]:
    f = a
    while f < b - 1e-6:
        yield f
        f += s
    yield b

def fcurve(idb: Animated, path: str, index: int = 0) -> bpy.types.FCurve:
    return next(c for c in bl.fcurves(idb) if c.data_path == path and c.array_index == index)

def set_interp(idb: Animated, kind: Interp = "LINEAR") -> None:
    """All F-curves of an ID to one interpolation."""
    for c in bl.fcurves(idb):
        for k in c.keyframe_points:
            k.interpolation = kind

def mat(name: str) -> tuple[bpy.types.Material, G, bpy.types.Node]:
    m, nt, o = new_mat(name)
    return m, G(nt), o

def bake(
    obj_: bpy.types.Object, path: str, fn: Callable[[int], Setting | Vector], f0: float, f1: float, index: int = -1
) -> None:
    """Key a property on every frame from fn(frame); linear between."""
    for f in range(int(f0) - 1, int(f1) + 2):
        v = fn(f)
        if index >= 0:
            cast(MutableSequence[Setting | Vector], getattr(obj_, path))[index] = v
        else:
            setattr(obj_, path, v)
        _ = obj_.keyframe_insert(path, frame=f, index=index)

def visible(o: bpy.types.Object, on: float, off: float | None = None) -> None:
    """Hard visibility: o renders for on<=f<off."""
    keys: list[tuple[float, bool]] = [(-10, True), (on, False)]
    if off is not None:
        keys.append((off, True))
    for f, h in keys:
        o.hide_render = h
        o.hide_viewport = False
        _ = o.keyframe_insert("hide_render", frame=f)

# ------------------------------------------------------------------ waves
class Band(NamedTuple):
    """Waves of about one length: centre wavelength m, slope of one wave, spread of directions (rad), number of
    triples, geometry?"""

    lam: float
    slope: float
    spread: float
    triples: int
    real: bool

BANDS: Final[tuple[Band, ...]] = (
    Band(44, 0.017, 0.30, 1, True),
    Band(21, 0.017, 0.42, 1, True),
    Band(11, 0.015, 0.55, 1, True),
    Band(6.0, 0.0135, 0.65, 1, True),
    Band(3.3, 0.013, 0.75, 2, True),
    Band(1.75, 0.012, 0.85, 2, False),
    Band(0.92, 0.011, 0.95, 2, False),
    Band(0.47, 0.010, 1.05, 2, False),
    Band(0.24, 0.009, 1.15, 2, False),
)
FINE: Final[tuple[Band, ...]] = (Band(0.115, 0.009, 1.3, 2, False), Band(0.055, 0.008, 1.4, 2, False))

@final
class Triple(NamedTuple):
    """Three waves that one vector node adds up: directions times wave number, speed per frame, phase, height; whether
    the mesh has them, and the wavelength of their band."""

    kx: F64
    ky: F64
    w: F64
    ph: F64
    a: F64
    real: bool
    lam: float

def _three(a: F64) -> Point:
    return float(a[0]), float(a[1]), float(a[2])

@final
class Waves:
    """Sum of travelling sines in groups of three. Real deep-water speeds (slowed by `slow`), so long waves overtake
    short ones."""

    def __init__(
        self,
        seed: int = 7,
        wind: float = -math.pi / 2,
        amp: float = 1.0,
        slow: float = 0.8,
        fine: bool = False,
        long: float = 1.0,
        short: float = 1.0,
        bands: Sequence[Band] = BANDS,
    ) -> None:
        r = np.random.default_rng(seed)
        self.triples: list[Triple] = []
        for lam, sl, spr, nt, real in (*bands, *(FINE if fine else ())):
            for _t in range(nt):
                ls = lam * np.exp(r.uniform(-0.28, 0.28, 3) + np.array([0.30, 0, -0.30]))
                th = wind + spr * r.uniform(-1, 1, 3) * np.array([0.45, 1, 1])
                k = 2 * math.pi / ls
                sl_ = sl * amp * (long if lam > 5 else short) * r.uniform(0.75, 1.2, 3)
                self.triples.append(
                    Triple(
                        kx=k * np.cos(th),
                        ky=k * np.sin(th),
                        w=np.sqrt(GRAV * k) * slow / 24,
                        ph=r.uniform(0, 2 * math.pi, 3),
                        a=sl_ / k,
                        real=real,
                        lam=lam,
                    )
                )

    def phase(self, g: G, t: Triple, x: X, y: X, ts: X) -> X:
        ph = g.v("MULTIPLY_ADD", g.xyz(x, x, x), _three(t.kx), _three(t.ph))
        ph = g.v("MULTIPLY_ADD", g.xyz(y, y, y), _three(t.ky), ph)
        return g.v("MULTIPLY_ADD", g.xyz(ts, ts, ts), _three(-t.w), ph)

    def height(self, g: G, x: X, y: X, ts: X, long_mask: X | None = None) -> X:
        """geometry: sum of the long waves"""
        z = functools.reduce(
            X.__add__, (g.dot(g.v("SINE", self.phase(g, t, x, y, ts)), _three(t.a)) for t in self.triples if t.real)
        )
        return z if long_mask is None else z * long_mask

    def slope(
        self,
        g: G,
        x: X,
        y: X,
        ts: X,
        dist: X,
        hcam: float,
        long_mask: X | None = None,
        short_mask: X | None = None,
        sharp: float = 1.0,
    ) -> tuple[X, X, X]:
        """(dh/dx,dh/dy) for the shader; every band fades out where it gets smaller than a pixel. Also returns the
        lost slope variance."""
        sx: X | None = None
        sy: X | None = None
        lost: X | None = None
        xx, yy, tt = g.xyz(x, x, x), g.xyz(y, y, y), g.xyz(ts, ts, ts)
        for t in self.triples:
            ph = g.v("MULTIPLY_ADD", xx, _three(t.kx), _three(t.ph))
            ph = g.v("MULTIPLY_ADD", yy, _three(t.ky), ph)
            ph = g.v("MULTIPLY_ADD", tt, _three(-t.w), ph)
            c = g.v("COSINE", ph)
            d = math.sqrt(t.lam * hcam * 2000 / 3.0) * sharp
            # 1 near, 0 beyond the distance where the wave is under three pixels deep
            fd = g.smooth(dist, d * 0.45, d * 1.9, 1.0, 0.0)
            ax = g.dot(c, _three(t.a * t.kx))
            ay = g.dot(c, _three(t.a * t.ky))
            m = fd
            if t.lam > 2.6 and long_mask is not None:
                m = m * long_mask
            if t.lam <= 2.6 and short_mask is not None:
                m = m * short_mask
            ax, ay = ax * m, ay * m
            sx = plus(sx, ax)
            sy = plus(sy, ay)
            var = float(np.sum((t.a * np.hypot(t.kx, t.ky)) ** 2) / 2)
            lost = plus(lost, (1.0 - fd) * var)
        if sx is None or sy is None or lost is None:
            raise ValueError("a sea without waves")
        return sx, sy, lost

# ------------------------------------------------------------------ the sea
def polar_mesh(name: str, half: float, cols: int, rows: int, r0: float = 0.22, r1: float = 9000.0) -> bpy.types.Mesh:
    """Fan of quads around the origin looking along +Y; rows spaced geometrically, so triangles have the same size on
    screen."""
    a = np.linspace(-half, half, cols)
    r = np.concatenate([[0.0], np.geomspace(r0, r1, rows - 1)])
    a_all, r_ = np.meshgrid(a, r)
    vs = np.stack([r_ * np.sin(a_all), r_ * np.cos(a_all), np.zeros_like(a_all)], -1).reshape(-1, 3)
    i = np.arange((rows - 1) * cols).reshape(rows - 1, cols)[:, :-1].ravel()
    f = np.stack([i, i + 1, i + cols + 1, i + cols], 1)[:, ::-1]
    me = bpy.data.meshes.new(name)
    me.vertices.add(len(vs))
    bl.fill(me.vertices, "co", vs.astype(np.float32).ravel())
    me.loops.add(f.size)
    bl.fill(me.loops, "vertex_index", f.astype(np.int32).ravel())
    me.polygons.add(len(f))
    bl.fill(me.polygons, "loop_start", np.arange(0, f.size, 4, dtype=np.int32))
    me.update(calc_edges=True)
    bl.fill(me.polygons, "use_smooth", np.ones(len(f), bool))
    return me

def sea(
    cam: bpy.types.Object,
    f0: int,
    f1: int,
    waves: Waves | None = None,
    hcam: float = 1.0,
    calm_short: Place | None = None,
    half: float = 0.72,
    cols: int = 360,
    rows: int = 560,
    yaw: float = 0.0,
    reflect: float = 1.0,
    r0: float = 0.045,
    power: float = 4.2,
    rough: float = 0.035,
    rmax: float = 0.23,
    calm: Place | None = None,
    gusts: float = 0.75,
    rings: Rings | None = None,
    shock: Callable[[G, X, X, X], tuple[X, X, X, X | None]] | None = None,
    extra: Place | None = None,
    deep: Point = (0.0012, 0.0011, 0.0013),
    haze: Callable[[G, X, X, X], tuple[Term, X]] | None = None,
    tail: bool = True,
    name: str = "Sea",
) -> bpy.types.Object:
    """Black water that follows the camera.
    hcam  typical camera height (for the level of detail) ; half: half opening angle of the mesh ; yaw: degrees, 0
    looks along +Y
    calm(g,x,y,t)->0..1 multiplies the long waves (e.g. calm water where she walks)
    rings(g,x,y,t)->(sx,sy,glow) extra slopes and light on the surface ; shock(g,x,y,t)->(flat 0..1, sx, sy, glow)
    extra(g,x,y,t)-> metres of additional real height (a travelling ridge) ; haze(g,x,y,dist)->(colour,opacity) lets
    the horizon sink into mist
    tail=False: gloss without the long tail of GGX. Needed together with night_mirror(): in the tail one ray out of a
    hundred finds the bright band, and far water is full of single sparks"""
    w = waves or Waves()
    me = polar_mesh(name, half, cols, rows)
    o = obj(name, me)
    sc = bl.scene()
    for f in range(f0 - 1, f1 + 2):
        sc.frame_set(f)
        p = cam.matrix_world.translation
        o.location = (p.x, p.y, 0)
        _ = o.keyframe_insert("location", frame=f)
    set_interp(o)
    o.rotation_euler = (0, 0, math.radians(yaw))
    # geometry: long waves
    ng = bl.geometry_group(name + "_swell")
    _ = bl.plug(ng, "Geometry", "NodeSocketGeometry")
    _ = bl.plug(ng, "Geometry", "NodeSocketGeometry", "OUTPUT")
    g = G(ng)
    gi, go = g.n("NodeGroupInput"), g.n("NodeGroupOutput")
    sp = g.n("GeometryNodeSetPosition")
    pos = X(g, g.n("GeometryNodeInputPosition").outputs[0], True)
    se = g.n("GeometryNodeSelfObject")
    oi = g.n("GeometryNodeObjectInfo", transform_space="ORIGINAL")
    _ = ng.links.new(se.outputs[0], oi.inputs[0])
    wl = X(g, oi.outputs["Location"], True)
    ca, sa = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    lx, ly, _ = g.sep(pos)
    wx, wy, _ = g.sep(wl)
    x = lx * ca - ly * sa + wx
    y = lx * sa + ly * ca + wy
    t = g.frame
    mk = calm(g, x, y, t) if calm else None
    z = w.height(g, x, y, t, mk)
    if shock:
        z = z * (1.0 - shock(g, x, y, t)[0])
    if extra:
        z = z + extra(g, x, y, t)
    far = g.smooth(g.length(pos), 120, 900, 1, 0)
    z = z * far
    _ = ng.links.new(gi.outputs[0], sp.inputs[0])
    g.put(g.xyz(0, 0, z), sp.inputs["Offset"])
    _ = ng.links.new(sp.outputs[0], go.inputs[0])
    _ = bl.nodes_modifier(o, ng, "swell")
    # shader
    m, g, out = mat(name)
    ps = g.position()
    x, y, _ = g.sep(ps)
    t = g.frame
    dist = g.camdist()
    mk = calm(g, x, y, t) if calm else None
    gust: X | None = None
    if gusts:
        n = g.noise(g.xyz(x * 0.030, y * 0.012, t * 0.0016), 1.0, 3, 0.5)
        gust = g.smooth(n, 0.34, 0.66, 1 - gusts, 1 + gusts * 0.45)
    if calm_short:
        cs = calm_short(g, x, y, t)
        gust = cs if gust is None else gust * cs
    sx, sy, lost = w.slope(g, x, y, t, dist, hcam, mk, gust)
    emi: X | None = None
    if shock:
        fl, kx, ky, kg = shock(g, x, y, t)
        keep = 1.0 - fl
        sx, sy, lost = sx * keep + kx, sy * keep + ky, lost * (keep * keep)
        emi = kg
    if rings:
        rx, ry, rg = rings(g, x, y, t)
        sx, sy = sx + rx, sy + ry
        emi = plus(emi, rg)
    nrm = g.norm(g.xyz(sx * -1.0, sy * -1.0, 1.0))
    geo = g.n("ShaderNodeNewGeometry")
    inc = X(g, geo.outputs["Incoming"], True)
    c = g.max(g.dot(nrm, inc), 0.0)
    fs = g.clamp(r0 + (1.0 - r0) * g.m("POWER", 1.0 - c, power)) * reflect
    ro = g.min(g.sqrt(lost * 1.1 + rough * rough), rmax)
    gl = g.n("ShaderNodeBsdfAnisotropic", distribution="GGX" if tail else "BECKMANN")
    g.put(g.xyz(fs, fs, fs), gl.inputs["Color"])
    g.put(ro, gl.inputs["Roughness"])
    g.put(nrm, gl.inputs["Normal"])
    sh = gl.outputs[0]
    e = g.emission((*deep, 1), 1.0)
    sh = g.add(sh, e)
    if emi is not None:
        sh = g.add(sh, g.emission((*WARM, 1), emi))
    if haze:
        col, op = haze(g, x, y, dist)
        sh = g.mixs(sh, g.emission(col, 1.0), op)
    _ = tree(m).links.new(sh, out.inputs["Surface"])
    me.materials.append(m)
    o["kind"] = "sea"
    return o

# ------------------------------------------------------------------ the light
def light_mat(
    name: str = "LIGHT",
    on: Switch | None = None,
    cam: float = 2.4,
    scene: float = 2.4,
    color: tuple[float, float, float] = WARM,
    fibres: float = 0.0,
    edge: float = 0.0,
    silk: tuple[float, float, float] | None = None,
) -> bpy.types.Material:
    """on: [(frame,value)] constant steps, or a function g->X. cam / scene: strength seen directly / seen in the water
    and on the haze.
    silk=(width, threads across, metres per wave of a thread): the light is no lamp but a hanging curtain, like the
    wall she touches in S05: threads of light that sink slowly, white where they gather, amber where they part, golden
    towards both edges.
    A unit box (scaled by the object) gives width 1; the third number then counts in heights."""
    m, g, o = mat(name)
    lp = g.lightpath("Is Camera Ray")
    s = lp * (cam - scene) + scene if cam != scene else g.m("ADD", scene, 0.0)
    col: Term = (*color, 1)
    if on is not None:
        s = s * g.switched(on, "on")
    if fibres or edge or silk:
        x, y, z = g.sep(X(g, g.n("ShaderNodeTexCoord").outputs["Object"], True))
        if fibres:
            s = s * (1.0 - fibres * g.smooth(g.noise(g.xyz(x * 1.0, y * 1.0, z * 0.004), 1.4, 3, 0.6), 0.35, 0.75))
        if silk:
            w, n, lz = silk
            u = x * (2.0 / w)
            t = g.frame
            sd = (zlib.crc32(name.encode()) % 997) * 0.37  # the same number for the same name in every process
            rim = g.smooth(g.abs(u), 0.42, 1.0)
            a = g.noise(g.xyz(u * n * 0.5 + sd, z / lz + t * 0.010, sd), 1.0, 2, 0.5, w=t * 0.006, dist=0.25)
            b = g.noise(g.xyz(u * n * 1.7 + sd * 2.1, z / lz * 0.6 + t * 0.017, sd + 7.0), 1.0, 1, 0.5, w=t * 0.009)
            q = g.smooth(a * 0.62 + b * 0.38, 0.34, 0.66)
            part = g.clamp((1.0 - q) * 0.60 + rim * 0.72)
            s = s * (1.0 - part * 0.55)
            col = g.mixc(
                a=g.mixc((1.0, 0.965, 0.90, 1), (1.0, 0.84, 0.62, 1), (1.0 - q) * 0.85),
                b=(1.0, 0.60, 0.24, 1),
                t=rim * rim * 0.85,
            )
    _ = g.nt.links.new(g.emission(col, s), o.inputs["Surface"])
    return m

def card(
    name: str,
    shader: Callable[[G, X, X, X], tuple[X | Point, X] | tuple[X | Point, X, X]],
    loc: Point,
    size: tuple[float, float],
    rot: Point = (math.pi / 2, 0, 0),
    shadow: bool = False,
) -> bpy.types.Object:
    """Additive sheet. shader(g,x,y,z)->(colour,strength[,opacity]) in world metres; opacity veils what is behind
    (mist)."""
    me = bpy.data.meshes.new(name)
    w, h = size[0] / 2, size[1] / 2
    me.from_pydata([(-w, -h, 0), (w, -h, 0), (w, h, 0), (-w, h, 0)], [], [(0, 1, 2, 3)])
    m, g, o = mat(name)
    me.materials.append(m)
    ob = obj(name, me, loc=loc, rot=rot)
    x, y, z = g.sep(g.position())
    r = shader(g, x, y, z)
    e = g.emission(r[0], r[1])
    tr = g.n("ShaderNodeBsdfTransparent")
    if len(r) == 3:
        k = 1.0 - r[2]
        g.put(g.xyz(k, k, k), tr.inputs[0])
    _ = g.nt.links.new(g.add(tr.outputs[0], e), o.inputs["Surface"])
    ob.visible_shadow = shadow
    ob.visible_diffuse = False
    ob.visible_volume_scatter = False
    ob["kind"] = "card"
    _ = lets_light(ob)
    return ob

def onto(g: G, y0: float = 900.0) -> tuple[X, X]:
    """Where the view ray (or the mirrored ray, for reflections) meets the plane y=y0 of the light: mist in front of a
    light glows most where you look through it into the light."""
    p = g.position()
    inc = g.once("INC", lambda: X(g, g.n("ShaderNodeNewGeometry").outputs["Incoming"], True))
    dx, dy, dz = g.sep(inc)
    x, y, z = g.sep(p)
    t = (y0 - y) / g.max(dy * -1.0, 1e-4)
    return x - dx * t, z - dz * t

def airlight(g: G, d: X, near: float = 0.55, wn: float = 12.0, far: float = 0.13, wf: float = 170.0) -> X:
    """glow of haze around a light at distance d (metres in the plane of the light): sharp core, long tail"""
    return near / (1.0 + d / wn) + far * g.exp(d * (-1.0 / wf))

def bank(
    name: str,
    y: float,
    height: float,
    glow: Glow,
    density: float = 0.5,
    scale: float = 0.02,
    drift: float = 1.5,
    on: Callable[[G], X] | None = None,
    width: float | None = None,
    seed: float = 0.0,
    detail: int = 6,
    squash: float = 0.32,
    floor: float = 0.25,
    col: Point = WARM_DEEP,
    x0: float = 0.0,
    gain: float = 1.0,
) -> bpy.types.Object:
    """A low bank of mist standing across the view at depth y: ragged top, denser at the water, lit from behind by the
    light. glow(g,xp,zp)->radiance; on(g)->0..1"""
    w = width or max(300, abs(y) * 3.2 + 400)

    def sh(g: G, x: X, _y: X, z: X) -> tuple[Point, X, X]:
        t = g.frame
        p = g.xyz((x + t * (drift / 24)) * scale, seed * 7.3 + t * 0.0011, z * scale / squash)
        n = g.noise(p, 1.0, detail, 0.56, w=t * 0.0045 + seed, dist=0.55)
        big = g.noise(g.xyz((x + t * (drift / 24)) * scale * 0.27, seed * 3.1, t * 0.0009), 1.0, 2, 0.5)
        top = height * g.smooth(big, 0.30, 0.72, 0.35, 1.25)
        fall = g.exp(z * -1.6 / top) * g.smooth(z, -1.0, 1.5)
        a = g.clamp(g.smooth(n, 0.30, 0.72, floor, 1.0) * fall) * density
        if on is not None:
            a = a * on(g)
        xp, zp = onto(g)
        l_ = glow(g, xp, zp) * gain
        return col, a * l_, a

    return card(name, sh, (x0, y, height * 2.0), (w, height * 4.4))

def seg_dist(g: G, x: X, z: X, cx: float, z0: float, z1: Number, hw: float = 0.0) -> X:
    """distance in the picture plane to an upright bar"""
    dx = g.max(g.abs(x - cx) - hw, 0.0)
    dz = g.max(g.max(z0 - z, z - z1), 0.0)
    return g.sqrt(dx * dx + dz * dz)

def monolith(
    mat_: bpy.types.Material,
    loc: Point = (0, 900, 0),
    size: Point = (26, 5, 300),
    name: str = "CURSOR",
) -> bpy.types.Object:
    return lets_light(box(name, size, mat_, loc=loc, origin="bottom"))

# ------------------------------------------------------------------ dust in the light
def _bead(name: str) -> bpy.types.Mesh:
    """A small ball that throws no shadow in the cel shader (see lets_light)."""
    bm = bmesh.new()
    _ = bmesh.ops.create_icosphere(bm, subdivisions=2, radius=1.0)
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    for p in me.polygons:
        p.use_smooth = True
    bl.fill(bl.layer(me, "_shell", "FLOAT", "POINT").data, "value", 2 * np.ones(len(me.vertices), np.float32))
    return me

def motes(
    name: str,
    cam: bpy.types.Object,
    f0: int,
    f1: int,
    n: int = 90,
    near: float = 1.2,
    far: float = 16,
    seed: int = 3,
    size: tuple[float, float] = (0.0012, 0.004),
    drift: Point = (0.12, -0.25, 0.05),
    strength: float = 3.0,
    on: Switch | None = None,
    lens: float = 30,
    spread: float = 1.15,
    zmin: float = 0.05,
    zmax: float = 6.0,
    color: Point = WARM,
    towards: Glow | Literal[False] | None = None,
    focus: float = 0.22,
    floor: float = 0.05,
) -> list[bpy.types.Object]:
    """A few specks floating in front of the camera; fixed in the world, drifting slowly. Nine tenths are tiny.
    towards(g,xp,zp)->0..1: only those between you and the light flare up (default: an upright light at x=0)."""
    r = np.random.default_rng(seed)
    me = _bead(name)
    m, g, o = mat(name)
    oi = g.n("ShaderNodeObjectInfo")
    rnd = X(g, oi.outputs["Random"])
    s = strength * (rnd * rnd * 0.85 + 0.15) * (0.72 + 0.28 * g.sin(rnd * 60.0 + g.frame * 0.05 + rnd * g.frame * 0.09))
    if towards is not False:
        xp, zp = onto(g)
        near_ = (
            towards(g, xp, zp) if towards else g.exp(seg_dist(g, xp, zp, 0, 0, 300, 13) * (-1.0 / (900 * focus * 0.45)))
        )
        s = s * (floor + (1 - floor) * near_)
    if on is not None:
        s = s * g.switched(on)
    ge = g.n("ShaderNodeNewGeometry")
    c = g.max(g.dot(X(g, ge.outputs["Normal"], True), X(g, ge.outputs["Incoming"], True)), 0.0)
    blob = c * c * c  # soft blobs of light, they never darken what is behind
    tr = g.n("ShaderNodeBsdfTransparent")
    _ = g.nt.links.new(g.add(tr.outputs[0], g.emission((*color, 1), s * blob)), o.inputs["Surface"])
    me.materials.append(m)
    sc = bl.scene()
    sc.frame_set(f0)
    m0 = cam.matrix_world.copy()
    sc.frame_set(f1)
    m1 = cam.matrix_world.copy()
    ls: list[bpy.types.Object] = []
    tn = 18 / lens * spread
    while len(ls) < n:
        d = near * (far / near) ** r.random()
        u = r.uniform(-1, 1) * tn * d
        v = r.uniform(-0.6, 1.6) * tn / 2.39 * d
        t = r.random()
        p = m0.lerp(m1, t) @ Vector((u, v, -d))
        if not zmin < p.z < zmax:
            continue
        s_ = (size[0] + (size[1] - size[0]) * r.random() ** 5) * (d**0.6)
        o_ = obj(f"{name}{len(ls)}", me)
        o_.scale = (s_, s_, s_)
        vel = Vector(drift) + Vector(xyz(r.normal(0, 0.08, 3)))
        tm = (f0 + f1) / 2
        ph = r.uniform(0, 6.28, 3)
        for f in range(f0 - 1, f1 + 2, 3):
            q = (f - tm) / 24
            o_.location = (
                p
                + vel * q
                + Vector(
                    (
                        0.05 * math.sin(q * 1.1 + ph[0]),
                        0.05 * math.sin(q * 0.9 + ph[1]),
                        0.04 * math.sin(q * 1.3 + ph[2]),
                    )
                )
            )
            _ = o_.keyframe_insert("location", frame=f)
        o_.visible_shadow = False
        o_.visible_glossy = False
        ls.append(o_)
    return ls

# ------------------------------------------------------------------ her footsteps on the water
# metres and seconds covered by the table
RING_R: Final[float] = 8.0
RING_T: Final[float] = 9.6

class Footfall(NamedTuple):
    """A foot comes down on the water at frame t; size: how strong, next to an ordinary step."""

    t: float
    x: float
    y: float
    size: float = 1.0

@final
class Flare(NamedTuple):
    """How a step lights the sea itself: a disc flares up and runs out as one ring of light over the black water.
    speed: metres per second, life: seconds, width: metres, blow: how much brighter it is in the first two frames;
    near, clear (metres): the ring dies while it comes from `clear` to `near` in front of the lens. So the light comes
    with the step, on the frame of the drum, and not with the ring that rushes past the lens"""

    speed: float
    strength: float
    life: float
    width: float
    blow: float = 0.0
    near: float = 0.0
    clear: float = 0.0

def ring_table(
    src: tuple[tuple[float, float], ...] = ((1.0, 0.045), (0.5, 0.09), (0.22, 0.18)),
    nr: int = 1600,
    nt: int = 768,
) -> bpy.types.Image:
    """What one foot does to still water, from the dispersion relation w^2 = g k + (sigma/rho) k^3: a short push of a
    few round patches (weight, radius in m: heel, sole, the hem that follows),
    written as a Hankel integral. Every wave length runs at its own speed, so the rings are crowded near the foot and
    wide outside, and there are more of them the older they get.
    Image RINGS: u = distance / RING_R, v = age / RING_T, red = slope outwards, green = height"""
    if known := bl.find(bpy.data.images, "RINGS"):
        return known
    h = hashlib.md5(repr((src, nr, nt, RING_R, RING_T, 3)).encode()).hexdigest()[:8]
    p = f"{R}/blender/shots/_cache/rings_{h}.npy"
    if not os.path.exists(p):
        from scipy.special import j0, j1

        k = np.geomspace(2 * np.pi / 14, 2 * np.pi / 0.012, 2600)
        dk = np.gradient(k)
        w = np.sqrt(GRAV * k + 7.3e-5 * k**3)
        r = (np.arange(nr) + 0.5) / nr * RING_R
        t = (np.arange(nt) + 0.5) / nt * RING_T
        s_ = sum((weight * a * a * np.exp(-((k * a) ** 2) / 4) for weight, a in src), np.zeros(len(k)))
        c = np.sin(np.outer(t, w)) * np.exp(-4.4e-5 * np.outer(t, k * k))
        kr = np.outer(k, r)
        q = (k * k / w * s_ * dk)[:, None]
        sl: F64 = c @ (j1(kr) * k[:, None] * q)
        he: F64 = c @ (j0(kr) * q)
        n = np.percentile(np.abs(sl[int(0.21 * nt), 40:]), 99.5)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        np.save(p + f".{os.getpid()}.npy", np.stack([sl / n, he / n], -1).astype("f4"))
        os.replace(p + f".{os.getpid()}.npy", p)  # 1 = steepest ring two beats after the step
    a: F32 = np.load(p)
    im = bpy.data.images.new("RINGS", a.shape[1], a.shape[0], alpha=False, float_buffer=True)
    _ = setup(im.colorspace_settings, name="Non-Color")
    px = np.ones((*a.shape[:2], 4), "f4")
    px[..., :2] = a
    px[..., 2] = 0
    bl.paint(im, px.ravel())
    im.update()
    im.pack()
    return im

def step_rings(
    steps: Sequence[Footfall],
    slope: float = 0.22,
    pace: float = 2.6,
    fade: float = 0.42,
    scale: float = 1.0,
    flash: float = 0.55,
    flash_r: float = 0.16,
    wob: float = 0.05,
    wave: Flare | None = None,
) -> Rings:
    """steps: her contacts with the water. Returns rings(g,x,y,t) for sea(). The rings carry no light of their own:
    they bend the mirror, and what they mirror is the upright light and its haze (see night_mirror).
    slope: steepness two beats after the step ; pace: how fast the water answers (1 = a real puddle; the sea of the
    film is livelier) ; fade: 1/s ; scale: size of the foot in human feet (a stele of light has a foot of 6) ; flash:
    light that wells up under the sole at the moment of the step ; wave: the step lights the sea itself"""
    im = ring_table()
    root = math.sqrt(scale)

    def f(g: G, x: X, y: X, t: X) -> tuple[X, X, X]:
        inc = X(g, g.n("ShaderNodeNewGeometry").outputs["Incoming"], True)
        foot = g.camdist() / (1600.0 * g.max(g.sep(inc)[2], 0.003)) / (0.09 * scale)
        seen = 1.0 / (1.0 + foot * foot)  # a pixel far away covers many waves: their slopes cancel out
        sx: X | None = None
        sy: X | None = None
        gl: X | None = None
        n = g.once(
            k="ring_wob", f=lambda: g.noise(g.xyz(x * 1.1 / scale, y * 1.1 / scale, t * 0.012), 1.0, 2, 0.5, color=True)
        )
        nx_, ny_, _ = g.sep(n)
        # the water she walks on is never quite still: no perfect circles
        xw, yw = x + (nx_ - 0.5) * wob * scale, y + (ny_ - 0.5) * wob * scale
        for st in steps:
            t0, px, py, q_ = st
            dx, dy = xw - px, yw - py
            r = g.max(g.sqrt(dx * dx + dy * dy), 1e-3)
            age = (t - t0) / 24.0
            red, _ = g.tex(im, r * (1.0 / (scale * RING_R)), age * (pace / (root * RING_T)))
            k = red * seen * g.exp(g.max(age, 0.0) * (-fade)) * g.smooth(age, 0.0, 0.10) * (slope * q_)
            ax, ay = k * dx / r, k * dy / r
            sx = plus(sx, ax)
            sy = plus(sy, ay)
            if flash:
                on = g.gt(t, t0 - 0.501)
                a0 = g.max(age, 0.0)
                e = (
                    g.exp((r / (flash_r * scale)) * (r / (flash_r * scale)) * -1.0)
                    * g.exp(a0 * -9.0)
                    * on
                    * (flash * q_)
                )
                gl = plus(gl, e)
            if wave is not None:
                on = g.gt(t, t0 - 0.501)
                a0 = g.max(age + 0.02, 0.0)
                r_ = wave.speed * a0 + 0.10
                b = g.gauss(r - r_, wave.width * (0.55 + 1.9 * a0)) * 1.0
                thread = g.once(
                    k="ring_thread",
                    f=lambda: g.smooth(g.noise(g.xyz(x * 5.0, y * 5.0, t * 0.05), 1.0, 3, 0.6), 0.25, 0.70, 0.35, 1.25),
                )
                disc = g.gauss(r, 0.55 + wave.speed * a0 * 0.55) * g.exp(a0 * -9.0) * 0.55
                e = (
                    (b * thread + disc)
                    * g.exp(a0 * (-1.0 / wave.life))
                    * (1.0 + g.exp(a0 * -24.0) * wave.blow)
                    * on
                    * (wave.strength * q_)
                    * g.smooth(age, wave.life * 3.2, wave.life * 2.2)
                )
                if wave.clear > 0:
                    near, clear = wave.near, wave.clear
                    e = e * g.once("ring_lens", lambda a=near, b=clear: g.smooth(g.camdist(), a, b))
                gl = plus(gl, e)
        if sx is None or sy is None:
            raise ValueError("rings without a step")
        return sx, sy, (gl if gl is not None else x * 0.0)

    return f

def train(
    way: Callable[[float], float],
    f0: float,
    f1: float,
    axis: Literal["x", "y"] = "y",
    width: float = 0.21,
    spread: float = 0.30,
    glow: float = 0.10,
    length: float = 2.6,
    beat: Callable[[float], float] | None = None,
    steep: float = 0.16,
) -> Rings:
    """The queen's train: her hem draws the water apart, two feathered lines of small waves open behind her like the
    wake of a ship and calm down. way(f) -> her position along `axis` (she walks towards + of it, at 0 of the other
    one).
    beat(f) -> 0..n strength on the beat. Returns rings(g,x,y,t) like step_rings()"""

    def f(g: G, x: X, y: X, t: X) -> tuple[X, X, X]:
        w = g.curve(way, f0 - 1, f1 + 1)
        a, b = (x, y) if axis == "y" else (y, x)
        s = w - b
        q = g.max(s, 0.0)
        n = g.noise(g.xyz(x * 1.7, y * 1.7, t * 0.012), 1.0, 3, 0.55) - 0.5
        aa = g.abs(a)
        sg = g.m("SIGN", a)
        k = g.curve(beat, f0 - 1, f1 + 1) if beat else 1.0
        on = g.smooth(s, -0.04, 0.10) * g.exp(q * (-1.0 / length)) * g.smooth(q, length * 2.4, length * 1.2)
        c = width + spread * q + n * (0.05 + 0.14 * q)
        u = aa - c
        # feathers: short crests set at an angle to the line, longer and calmer the older they are
        env = g.exp((u / (0.045 + 0.13 * q)) * (u / (0.045 + 0.13 * q)) * -1.0) * on
        lam = 0.050 + 0.055 * q
        ph = (u * 0.80 + s * 0.42) * (2 * math.pi) / lam + n * 5.0
        sl = g.cos(ph) * env * (steep * k)
        e = env * g.smooth(g.sin(ph), 0.55, 1.0) * (glow * k)
        lx, ls = sl * 0.80 * sg, sl * -0.42
        return (lx, ls, e) if axis == "y" else (ls, lx, e)

    return f

def both(*fs: Rings) -> Rings:
    """adds up several rings functions"""

    def f(g: G, x: X, y: X, t: X) -> tuple[X, X, X]:
        rs = [q(g, x, y, t) for q in fs]
        sx, sy, glow = (functools.reduce(X.__add__, q) for q in zip(*rs, strict=True))
        return sx, sy, glow

    return f

# ------------------------------------------------------------------ the sun of upright strokes
# SUN_N rays, see FILM_BIBLE "The number 24": 24, never 16
SUN: Final[tuple[float, float, float]] = (0.0, 900.0, 150.0)
SUN_Q: Final[int] = SUN_N // 4
SUN_A: Final[float] = 2 * math.pi / SUN_N

def raylen(k: int) -> float:
    return RAYLEN[k % SUN_N]

def ray_lengths(g: G, idx: X) -> X:
    n = g.n("ShaderNodeValToRGB")
    if (cr := bl.exact(n, bpy.types.ShaderNodeValToRGB).color_ramp) is None:
        raise ValueError("a colour ramp without colours")
    cr.interpolation = "CONSTANT"
    m = SUN_N + 1
    while len(cr.elements) < m:
        _ = cr.elements.new(1.0)
    for i, e in enumerate(cr.elements):
        v = raylen(i) / 2
        e.position = max(0, (i - 0.5) / m)
        e.color = (v, v, v, 1)
    g.put(idx / float(m), n.inputs[0])
    s = g.n("ShaderNodeSeparateColor")
    _ = g.nt.links.new(n.outputs[0], s.inputs[0])
    return X(g, s.outputs[0]) * 2.0

def sun_field(
    g: G, xp: X, zp: X, u: Number, width: Number, hs: float = 300, w: float = 26, c: Point = SUN
) -> tuple[X, X, X, X, X]:
    """For a point in the plane of the sun: (d distance to the nearest stroke, r distance to the centre, phi angle to
    the stroke of this sector, L its length, k its number). d looks at both neighbours, so the glow has no seams."""
    dx, dz = xp - c[0], zp - c[2]
    r = g.max(g.sqrt(dx * dx + dz * dz), 1e-3)
    a = g.atan2(g.abs(dx), g.abs(dz))
    st = g.max(u * SUN_A, 1e-4)
    j = g.min(g.floor(a / st + 0.5), float(SUN_Q))
    phi = a - j * st
    h = float(SUN_N // 2)
    right, up = g.gt(dx, 0.0), g.gt(dz, 0.0)

    def stroke(j: X, phi: X) -> tuple[X, X, X]:
        k = right * (up * j + (1.0 - up) * (h - j)) + (1.0 - right) * ((1.0 - up) * (h + j) + up * (2 * h - j))
        long = (1.0 + (ray_lengths(g, k) - 1.0) * u) * (hs / 2)
        lat = g.max(r * g.abs(g.sin(phi)) - width * (w / 2), 0.0)
        al = g.max(r * g.cos(phi) - long, 0.0)
        return g.sqrt(lat * lat + al * al), long, k

    d, ls, k = stroke(j, phi)
    o = g.gt(phi, 0.0) * 2.0 - 1.0
    j2 = g.min(g.max(j + o, 0.0), float(SUN_Q))
    d2, _, _ = stroke(j2, a - j2 * st)
    return g.min(d, d2), r, phi, ls, k

# ------------------------------------------------------------------ the heroine in these shots
def contacts(actor: Actor, f0: float, f1: float) -> list[Footfall]:
    """her foot falls, for step_rings()"""
    ls = [Footfall(p.t, p.pos.x, p.pos.y) for sd in "LR" for p in actor.plants[sd] if f0 - 1e-6 <= p.t <= f1]
    return sorted(ls)

def world_setup(
    glow_z: tuple[float, float] = (0, 300),
    y0: float = 900.0,
    density: float = 1.0,
    banks: Sequence[tuple[float, float, float]] = (
        (820, 46, 0.75),
        (560, 30, 0.55),
        (330, 20, 0.42),
        (170, 11, 0.30),
    ),
    halo_size: tuple[float, float] = (4600, 1700),
    on: Callable[[G], X] | None = None,
    gain: float = 1.0,
) -> Glow:
    """The night of act 1: tower, halo, banks of mist. Returns the airlight function."""

    def glow(g: G, xp: X, zp: X) -> X:
        return airlight(g, seg_dist(g, xp, zp, 0, *glow_z, 13)) * gain

    def halo(g: G, x: X, _y: X, z: X) -> tuple[Point, X]:
        t = g.frame
        n = g.noise(g.xyz(x * 0.0045, t * 0.0011, z * 0.0075 - t * 0.0018), 1.0, 5, 0.55, w=t * 0.004, dist=0.5)
        den = g.smooth(n, 0.25, 0.78, 0.55, 1.30) * (0.42 + 0.75 * g.exp(z * (-1 / 60.0))) * 0.72 * density
        if on:
            den = den * on(g)
        return WARM_DEEP, glow(g, x, z) * den

    _ = card("HALO", halo, (0, y0 + 30, 400), halo_size)
    for k, (y, h, d) in enumerate(banks):
        _ = bank(
            name=f"BANK{k}",
            y=y,
            height=h,
            density=d * density,
            scale=0.9 / h,
            drift=1.2 + k * 0.5,
            glow=glow,
            on=on,
            seed=k + 1.0,
            gain=1.25,
        )
    return glow

def night_mirror(
    level: float = 1.0,
    az: float = 0.0,
    wide: float = 38.0,
    el: float = 25.0,
    high: float = 8.0,
    floor: float = 0.045,
    on: Switch | None = None,
    col: Point = WARM,
) -> bpy.types.World:
    """What the black water mirrors besides the light itself: the glow of the upright light in the high mist, a soft
    band some way above the horizon. The lens never sees it and flat water does not mirror it either (flat water near
    us shows the dark just over the horizon);
    only the side of a wave that leans towards us catches it. So the light draws the rings, the swell and the wake,
    bright towards the light and dying out sideways. az: direction of the light (degrees, 0 = +Y, + = right), wide:
    its width, el/high: height and thickness of the band"""
    w = bl.world()
    nt = tree(w)
    g = G(nt)
    bg = next(n for n in nt.nodes if n.type == "BACKGROUND")
    d = X(g, g.n("ShaderNodeTexCoord").outputs["Generated"], True)
    x, y, z = g.sep(g.norm(d))
    e = g.m("ARCSINE", g.min(g.max(z, -1.0), 1.0)) * (180 / math.pi)
    a = g.atan2(x, y) * (180 / math.pi) - az
    a = g.abs(a)
    n = g.noise(g.xyz(x * 2.2, y * 2.2, z * 6.0), 1.0, 3, 0.55)
    side = floor + (1.0 - floor) * g.exp((a / wide) * (a / wide) * -1.0)
    band = g.exp(((e - el) / high) * ((e - el) / high) * -1.0) * g.smooth(n, 0.25, 0.75, 0.55, 1.25)
    s = side * band * g.lightpath("Is Glossy Ray") * level
    if on is not None:
        s = s * g.switched(on)
    g.put((*col, 1), bg.inputs[0])
    g.put(s, bg.inputs[1])
    return w

def toon_groups() -> list[bpy.types.ShaderNodeTree]:
    """the cel shader groups of this scene (cloth, hair, face)"""
    return [
        n
        for n in bpy.data.node_groups
        if isinstance(n, bpy.types.ShaderNodeTree)
        and n.name.startswith("OpusToon")
        and any(x.type == "EMISSION" for x in n.nodes)
    ]

def toon_uplight(
    pulse: Callable[[G], X],
    colour: Point = WARM,
    reach: float = 0.55,
    gain: float = 1.0,
    wrap: float = 0.35,
) -> None:
    """Light that comes from the water: patches the cel shader of this scene only. pulse(g)->0..n, reach: height in
    metres over which it dies. wrap: how far up a surface may look (normal z) and still catch it: .35 undersides only,
    .9 the whole flank of a skirt."""
    for ng in toon_groups():
        g = G(ng)
        em = next(n for n in ng.nodes if n.type == "EMISSION")
        src = bl.fed(em.inputs[0])
        geo = g.n("ShaderNodeNewGeometry")
        _nx, _ny, nz = g.sep(X(g, geo.outputs["Normal"], True))
        _x, _y, z = g.sep(X(g, geo.outputs["Position"], True))
        k = g.exp(g.max(z, 0.0) * (-1.0 / reach)) * g.smooth(nz, wrap, -0.25) * pulse(g) * gain
        gi = next(n for n in ng.nodes if n.type == "GROUP_INPUT")
        base = X(g, gi.outputs["Base"], True)
        add = g.v("MULTIPLY", base, g.xyz(k * colour[0], k * colour[1], k * colour[2]))
        _ = ng.links.new((X(g, src, True) + add).s, em.inputs[0])

def _smooth_step(n: bpy.types.Node) -> bool:
    return isinstance(n, bpy.types.ShaderNodeMapRange) and n.interpolation_type == "SMOOTHSTEP"

def toon_waves(shift: Place, gain: Place) -> None:
    """Let something travel over her: shift(g,x,y,z) is added to N.L (moves the border between light and shadow),
    gain(g,x,y,z) multiplies the brightness."""
    for ng in toon_groups():
        g = G(ng)
        em = next(n for n in ng.nodes if n.type == "EMISSION")
        st = bl.fed(em.inputs[1])
        lit = next(
            n
            for n in ng.nodes
            if _smooth_step(n) and (feed := bl.source(n.inputs["Value"])) and bl.node_of(feed).type == "VECT_MATH"
        )
        nd = bl.fed(lit.inputs["Value"])
        x, y, z = g.sep(X(g, g.n("ShaderNodeNewGeometry").outputs["Position"], True))
        _ = ng.links.new((X(g, nd) + shift(g, x, y, z)).s, lit.inputs["Value"])
        _ = ng.links.new((X(g, st) * gain(g, x, y, z)).s, em.inputs[1])

# ------------------------------------------------------------------ camera with a level horizon
# verticals stay vertical (rising front instead of tilt)
def rail(
    cam: bpy.types.Object,
    keys: Sequence[tuple[float, Point, float, float, float]] | Callable[[float], View],
    f0: float | None = None,
    f1: float | None = None,
    shake: Callable[[float], tuple[float, float]] | None = None,
) -> Callable[[float], View]:
    """keys: [(frame,(x,y,z),yaw degrees (0 = +Y, + = to the left),horizon (fraction of the frame height from
    below),lens)]. Smooth path, keyed on every frame.
    Values may be functions of the frame instead: rail(cam, fn, f0, f1) with fn(f)->(loc,yaw,horizon,lens).
    shake(f)->(dx,dz) in fractions of the frame width"""
    sc = bl.scene()
    asp = sc.render.resolution_y / sc.render.resolution_x
    cam.rotation_mode = "QUATERNION"
    fn: Callable[[float], View]
    if callable(keys):
        fn = keys
    else:
        ks = [(k[0], np.array([*k[1], k[2], k[3], k[4]], float)) for k in sorted(keys, key=lambda k: k[0])]
        f0 = ks[0][0] if f0 is None else f0
        f1 = ks[-1][0] if f1 is None else f1
        ts = np.array([k[0] for k in ks], float)
        ps = np.stack([k[1] for k in ks])
        ms = np.zeros_like(ps)  # monotone-ish cubic: no overshoot on holds
        d = np.diff(ps, axis=0) / np.diff(ts)[:, None]
        for i in range(1, len(ks) - 1):
            a, b = d[i - 1], d[i]
            h0, h1 = ts[i] - ts[i - 1], ts[i + 1] - ts[i]
            m = (a * h1 + b * h0) / (h0 + h1)
            lim = 3 * np.minimum(np.abs(a), np.abs(b))
            ms[i] = np.where(a * b <= 0, 0, np.sign(m) * np.minimum(np.abs(m), lim))
        ms[0] = d[0]
        ms[-1] = d[-1]

        def along(f: float) -> View:
            f = min(max(f, ts[0]), ts[-1])
            i = min(int(np.searchsorted(ts, f, side="right") - 1), len(ks) - 2)
            h = ts[i + 1] - ts[i]
            u = (f - ts[i]) / h
            v: F64 = (
                ps[i] * (2 * u**3 - 3 * u * u + 1)
                + ms[i] * h * (u**3 - 2 * u * u + u)
                + ps[i + 1] * (-2 * u**3 + 3 * u * u)
                + ms[i + 1] * h * (u**3 - u * u)
            )
            return v[:3], v[3], v[4], v[5]

        fn = along
    if f0 is None or f1 is None:
        raise ValueError("a camera that follows a formula needs its first and its last frame")
    for f in range(int(f0) - 1, int(f1) + 2):
        loc, yaw, hor, lens = fn(f)
        cam.location = xyz(loc)
        a = math.radians(yaw)
        cam.rotation_quaternion = Vector((-math.sin(a), math.cos(a), 0)).to_track_quat("-Z", "Y")
        glass = bl.lens(cam)
        glass.lens = lens
        sx, sy = shake(f) if shake else (0, 0)
        glass.shift_y = (0.5 - hor) * asp + sy
        glass.shift_x = sx
        _ = cam.keyframe_insert("location", frame=f)
        _ = cam.keyframe_insert("rotation_quaternion", frame=f)
        for p in ("lens", "shift_x", "shift_y"):
            _ = glass.keyframe_insert(p, frame=f)
    set_interp(cam)
    set_interp(bl.lens(cam))
    return fn

def hair_light(k: float = 0.6, names: Sequence[str] = ("hair",), rim: float = 0.45, glow: float = 0.0) -> None:
    """Back light through the hair: raises the shaded side towards the lit colour, so the only colour of act 1 stays
    orange instead of blood red."""
    for m in bpy.data.materials:
        if (nt := m.node_tree) is None or not any(n in m.name.lower() for n in names):
            continue
        if t := bl.find(nt.nodes, "TOON"):
            i = t.inputs["Shade"]
            b = t.inputs["Base"]
            put(t.inputs["RimScale"], number(t.inputs["RimScale"]) * rim)
            # a white rim on every lock would bleach her
            put(t.inputs["Glow"], number(t.inputs["Glow"]) + glow)
            shade, base = bl.source(i), bl.source(b)
            if shade is None and base is None:
                put(i, tuple(a + (c - a) * k for a, c in zip(vector(i), vector(b), strict=True)))
            else:
                g = G(nt)
                a = X(g, shade, True) if shade else tuple(vector(i))
                c = X(g, base, True) if base else tuple(vector(b))
                _ = nt.links.new(g.mixc(a, c, k).s, i)

def lets_light(o: bpy.types.Object) -> bpy.types.Object:
    """The cel shader looks for shadows with rays towards its light; surfaces marked like this do not block them
    (walls of light, cards, dust). 2 and not 1: an ink hull is 1, and for the hair the hull of a bow still counts as
    the bow."""
    me = mesh(o)
    if bl.find(me.attributes, "_shell") is None:
        _ = bl.layer(me, "_shell", "FLOAT", "POINT")
    bl.fill(bl.layer_of(me, "_shell").data, "value", 2 * np.ones(len(me.vertices), np.float32))
    return o

def splashes(
    steps: Sequence[Footfall],
    n: int = 11,
    seed: int = 4,
    strength: float = 1.5,
    size: tuple[float, float] = (0.0016, 0.0042),
    up: tuple[float, float] = (0.45, 1.25),
    out: tuple[float, float] = (0.25, 0.95),
    heading: tuple[float, float] = (0, 1),
) -> None:
    """A handful of drops leaves the water with every foot fall and catches the light."""
    r = np.random.default_rng(seed)
    me = _bead("DROPLET")
    m, g, o = mat("DROPLET")
    rnd = X(g, g.n("ShaderNodeObjectInfo").outputs["Random"])
    ge = g.n("ShaderNodeNewGeometry")
    c = g.max(g.dot(X(g, ge.outputs["Normal"], True), X(g, ge.outputs["Incoming"], True)), 0.0)
    _ = g.nt.links.new(
        g.emission((*WARM, 1), strength * (0.25 + 0.75 * rnd) * (0.35 + 1.0 * (1.0 - c))), o.inputs["Surface"]
    )
    me.materials.append(m)
    for t0, px, py, _ in steps:
        for _i in range(n):
            th = r.uniform(0, 2 * math.pi)
            d = Vector((math.cos(th), math.sin(th), 0))
            p0 = Vector((px, py, 0.004)) + Vector((d.x * 0.045, d.y * 0.10, 0))
            v = d * r.uniform(*out) + Vector((heading[0], heading[1], 0)) * 0.25 + Vector((0, 0, r.uniform(*up)))
            s_ = r.uniform(*size) * (1 if r.random() < 0.8 else 1.6)
            fs = math.floor(t0 + 1e-6)
            ob = obj("DROPLET", me)
            ob.visible_shadow = False
            t_ = 2 * v.z / 9.81
            for f in range(fs - 1, fs + int(t_ * 24) + 3):
                q = max(0, (f - t0) / 24)
                p = p0 + v * q - Vector((0, 0, 4.905 * q * q))
                k = 0 if f < t0 - 0.5 or p.z < 0 else s_
                ob.location = p
                ob.scale = (k, k, k)
                _ = ob.keyframe_insert("location", frame=f)
                _ = ob.keyframe_insert("scale", frame=f)
            set_interp(ob)
            visible(ob, fs, fs + int(t_ * 24) + 2)

# ------------------------------------------------------------------ cast + performance + physics, baked once
@final
class Baking:
    """Several render processes start at once: the first one bakes, the others wait for its result."""

    def __init__(self, path: str, ready: Callable[[], bool]) -> None:
        self.lock: str = path + ".lock"
        self.ready: Callable[[], bool] = ready
        self.mine: bool = False

    def __enter__(self) -> bool:
        os.makedirs(os.path.dirname(self.lock), exist_ok=True)
        t = time.time()
        self.mine = False
        while not self.ready():
            try:
                os.mkdir(self.lock)
                self.mine = True
                break
            except FileExistsError:
                try:
                    old = time.time() - os.path.getmtime(self.lock)
                except OSError:
                    continue
                if old > 420 or time.time() - t > 480:
                    break  # the other process died: bake here as well
                time.sleep(1.0)
        return self.ready()

    def __exit__(
        self, _kind: type[BaseException] | None, _error: BaseException | None, _trace: TracebackType | None
    ) -> None:
        if self.mine:
            with contextlib.suppress(OSError):
                os.rmdir(self.lock)

def heroine(
    shot: Shot,
    choreo: Callable[[bpy.types.Object], Actor],
    f0: int,
    f1: int,
    wind: Callable[[], Air] | None = None,
    extra: tuple[object, ...] = (),
    gain: Gains | None = None,
) -> tuple[bpy.types.Object, Actor]:
    """-> (rig, actor). choreo(rig) builds and returns the anim.Actor (cheap); keys and physics are baked once and
    cached in char/out/_opening until the model, anim.py, dyn.py, the choreography or `extra` change.
    --rebake forces a new bake; --fast takes the newest bake of the same choreography even if the model or the
    libraries have moved on (also the fallback when a bake fails)."""

    def stamp(p: str) -> str:
        return f"{os.path.getmtime(p):.0f}" if os.path.exists(p) else "-"

    def md(t: str) -> str:
        return hashlib.md5(t.encode()).hexdigest()[:8]

    h1 = md(
        inspect.getsource(choreo) + (inspect.getsource(wind) if wind else "") + repr((f0, f1, extra, gain, shot.proxy))
    )
    own = os.environ.get("CLAUDE_BLEND")
    h2 = md(
        (own + stamp(own) if own else stamp(R + "/char/claude.blend"))
        + stamp(R + "/char/lib/anim.py")
        + stamp(R + "/char/lib/gait.py")
        + stamp(R + "/char/lib/dyn.py")
        + stamp(R + "/char/lib/life.py")
        + stamp(R + "/char/lib/life.npz")
    )
    base = f"{R}/char/out/_opening/{shot.id}_{h1}"
    d = f"{base}_{h2}"
    blend = "/char/claude.blend"

    def newest() -> str | None:
        return next(
            (
                x.replace(os.sep, "/")
                for x in sorted(glob.glob(base + "_*"), key=os.path.getmtime, reverse=True)
                if os.path.exists(x + blend)
            ),
            None,
        )

    def load(q: str) -> tuple[bpy.types.Object, Actor]:
        os.environ["CLAUDE_BLEND"] = q + blend
        r = _cast.load("final")
        say("PHYSICS cached", q)  # the cached file holds the model and her baked keys
        if own:
            os.environ["CLAUDE_BLEND"] = own
        else:
            del os.environ["CLAUDE_BLEND"]
        return r, choreo(r)

    def fresh() -> tuple[bpy.types.Object, Actor]:
        try:
            return _bake_her(shot, choreo, f0, f1, wind() if wind else None, gain, d, blend)
        except _BakeFailed:
            q = newest()
            say("PHYSICS bake failed, using", q)
            if not q:
                raise
            _clear_her()
            return load(q)

    if "--rebake" in shot.args:
        return fresh()
    if "--fast" in shot.args and not os.path.exists(d + blend) and (q := newest()):
        return load(q)
    with Baking(d, lambda: os.path.exists(d + blend)) as ok:
        return load(d) if ok else fresh()

class _BakeFailed(RuntimeError):
    """Her keys or her physics could not be made; an older bake of the same performance may still serve."""

def _clear_her() -> None:
    for o in list(bpy.data.collections["HEROINE"].objects):
        bpy.data.objects.remove(o)
    bpy.data.collections.remove(bpy.data.collections["HEROINE"])
    for ng in list(bpy.data.node_groups):
        bpy.data.node_groups.remove(ng)
    for m in list(bpy.data.materials):
        bpy.data.materials.remove(m)

def _bake_her(
    shot: Shot,
    choreo: Callable[[bpy.types.Object], Actor],
    f0: int,
    f1: int,
    wind: Air | None,
    gain: Gains | None,
    d: str,
    blend: str,
) -> tuple[bpy.types.Object, Actor]:
    from char.lib import dyn

    rig = shot.cast()
    a = choreo(rig)
    try:
        _ = a.bake(f0 - 50, f1 + 1)
        _ = dyn.bake(rig, f0, f1, wind=wind, gain=gain)
    except Exception as error:
        traceback.print_exc()
        raise _BakeFailed(shot.id) from error
    for old in glob.glob(f"{R}/char/out/_opening/{shot.id}_*"):
        if old.replace(os.sep, "/") != d and time.time() - os.path.getmtime(old) > 7200:
            shutil.rmtree(old, ignore_errors=True)
    os.makedirs(d + "/char", exist_ok=True)
    t = f"{d}/char/tmp{os.getpid()}.blend"
    bpy.data.libraries.write(
        t, {rig, bpy.data.objects["TOON_KEY"], *rig.children_recursive}, path_remap="ABSOLUTE", fake_user=True
    )
    with contextlib.suppress(OSError):
        os.replace(t, d + blend)
    return rig, a

def drawn_face(
    shot: Shot,
    rig: bpy.types.Object,
    track: FaceTrack,
    f0: int,
    f1: int,
    px: int = 2048,
    insets: Sequence[str] = (),
    glow: float | None = None,
    eyes_to: Callable[[float], Vec] | None = None,
    step: int = 4,
    through: float = 0.5,
) -> str | None:
    """Bakes a face track (see char/lib/face.py) once and plays it. eyes_to(f)->world point: the gaze follows it."""
    from char.lib import face

    if "head" not in bpy.data.objects or "face" not in bpy.data.materials:
        return None  # stand-in
    if eyes_to:
        gx: list[tuple[float, FaceValue]] = []
        gy: list[tuple[float, FaceValue]] = []
        for f in (*range(f0, f1 + 1, step), f1):
            a = face.gaze_to(rig, eyes_to(f), f)
            gx.append((f, round(a[0], 2)))
            gy.append((f, round(a[1], 2)))
        track = {**track, "gaze_x": gx, "gaze_y": gy}
    k = hashlib.md5(
        (
            repr(
                {
                    a: [
                        (f, (v if not isinstance(v, np.ndarray) else hashlib.md5(v.tobytes()).hexdigest()))
                        for f, v in b
                    ]
                    for a, b in track.items()
                }
            )
            + str(px)
            + str(insets)
            + face.version()
        ).encode()
    ).hexdigest()[:10]
    d = f"{R}/char/out/_opening/face_{shot.id}_{k}"
    with Baking(d, lambda: os.path.exists(d + "/done")) as ok:
        if not ok:
            _ = face.bake_face(track, f0, f1, d, px=px)
            for r in insets:
                _ = face.bake_face(track, f0, f1, d, px=px, region=r)
            _ = Path(d + "/done").write_text("ok")
    _ = face.apply_face(bpy.data.objects["head"], d)
    _ = face.see_through(amount=through)
    if glow is not None:
        face.set_glow(None, glow)
    return d

def bar_reflection(
    px: int = 512, w: float = 0.15, h: float = 1.15, color: tuple[int, int, int] = (255, 244, 226)
) -> U8:
    """the upright light as she sees it: reflection for her iris"""
    a = np.zeros((px, px, 4), np.uint8)
    grid: F64 = np.mgrid[0:px, 0:px] / (px - 1) * 2 - 1
    y, x = grid
    m = np.clip((w - np.abs(x)) / 0.03 + 0.5, 0, 1) * np.clip((h - np.abs(y)) / 0.1 + 0.5, 0, 1)
    a[..., :3] = color
    a[..., 3] = (255 * m).astype(np.uint8)
    return a

def toon_lamp(
    point: Point,
    radius: float,
    pulse: Callable[[G], X],
    colour: Point = (1.0, 0.80, 0.58),
    wrap: float = 0.55,
    edge: float = 0.9,
) -> None:
    """A small warm lamp for the cel shader: wraps round forms near `point`, brightest on the edges that turn towards
    it. pulse(g)->0..n"""
    for ng in toon_groups():
        g = G(ng)
        em = next(n for n in ng.nodes if n.type == "EMISSION")
        src = bl.fed(em.inputs[0])
        ge = g.n("ShaderNodeNewGeometry")
        n_ = X(g, ge.outputs["Normal"], True)
        v_ = X(g, ge.outputs["Incoming"], True)
        d = g.v("SUBTRACT", point, X(g, ge.outputs["Position"], True))
        r = g.max(g.length(d), 1e-3)
        l_ = g.v("SCALE", d, scale=1.0 / r)
        w = g.clamp((g.dot(n_, l_) + wrap) / (1.0 + wrap))
        f = 1.0 - g.max(g.dot(n_, v_), 0.0)
        k = g.exp((r / radius) * (r / radius) * -1.0) * (w * w * 0.75 + f * f * w * edge) * pulse(g)
        gi = next(n for n in ng.nodes if n.type == "GROUP_INPUT")
        add = g.v("MULTIPLY", X(g, gi.outputs["Base"], True), g.xyz(k * colour[0], k * colour[1], k * colour[2]))
        _ = ng.links.new((X(g, src, True) + add).s, em.inputs[0])
