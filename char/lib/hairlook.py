from __future__ import annotations

from collections.abc import Sequence
import math
import os
from typing import Final, Literal, NamedTuple, final

from char.lib import toon
from common import bl
from common.bl import plug, setup, tree
from common.kinds import F32, F64, Floats
from common.paths import ROOT

import bpy
import numpy as np

TEX: Final[str] = ROOT + "/char/tex/hair"
VER: Final[str] = "p6"
# millimetres and pixels of the strand maps
WMM: Final[float] = 640.0
HMM: Final[float] = 1200.0
TW: Final[int] = 8192
TH: Final[int] = 2048

# ------------------------------------------------------------------ strand maps
def _smooth(a: F64, b: F64, x: F64) -> F64:
    t: F64 = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)

class _Wave(NamedTuple):
    amp: float
    across: int
    down: int
    phase: float

@final
class _Flow:
    """a gentle periodic drift of the hairs to the side, so that no strand is a ruled line: x' = x + warp(x,v)"""

    def __init__(self, r: np.random.Generator) -> None:
        self.waves: list[_Wave] = [
            _Wave(
                amp * r.uniform(0.7, 1.2),
                int(r.integers(n0, n1 + 1)),
                int(r.integers(1, m + 1)) * (1 if r.random() < 0.5 else -1),
                r.random() * 6.283,
            )
            for n0, n1, m, amp, k in ((3, 8, 2, 1.25, 4), (14, 26, 3, 0.22, 4))
            for _ in range(k)
        ]

    def __call__(self, x: Floats, v: Floats) -> Floats:
        way: Floats = np.zeros((), x.dtype)
        for w in self.waves:
            way = way + w.amp * np.sin(6.28318530718 * (w.across * x / WMM + w.down * v) + w.phase)
        return way

    def line(self, c: float, v: F64) -> F64:
        """the hair that belongs to the constant c, as x(v)"""
        x: F64 = np.full(len(v), float(c))
        for _ in range(12):
            x = np.asarray(c - self(x, v), np.float64)
        return x

def _cells(r: np.random.Generator, w: float, cv: float) -> F64:
    n = round(WMM / w)
    q: F64 = np.exp(r.normal(0, cv, n))
    return np.r_[0, np.cumsum(q)] / q.sum() * WMM

def _along(r: np.random.Generator, n: int, k: int, h: int) -> F32:
    """n smooth periodic functions of v with k free values each, 0..1 evenly spread"""
    p: F64 = r.random((n, k))
    v: F64 = np.arange(h) / h * k
    i = v.astype(int)
    f: F64 = v - i
    f = (f * f * (3 - 2 * f))[None]
    y: F64 = p[:, i % k] * (1 - f) + p[:, (i + 1) % k] * f
    return np.clip(0.5 + (y - 0.5) * 1.25, 0, 1).astype(np.float32)

type Range = tuple[float, float]

def strand_maps() -> tuple[str, str]:
    a, b = f"{TEX}/hairs_a_{VER}.png", f"{TEX}/hairs_b_{VER}.png"
    if os.path.exists(a) and os.path.exists(b):
        return a, b
    from PIL import Image

    r = np.random.default_rng(5606)
    f_all = _Flow(r)
    v = ((np.arange(TH) + 0.5) / TH).astype(np.float32)[:, None]
    x = ((np.arange(TW) + 0.5) / TW * WMM).astype(np.float32)[None]
    xs = np.mod(x + f_all(x, v).astype(np.float32), WMM)
    row = np.arange(TH)[:, None]
    kx, ky = TW / WMM, TH / HMM

    def level(w: float, cv: float, k: int) -> tuple[F64, F32, F32]:
        """strands of about w mm: their borders | place in the strand 0..1 | a slow value per strand"""
        edges = _cells(r, w, cv)
        i = np.clip(np.searchsorted(edges, xs.ravel(), side="right") - 1, 0, len(edges) - 2).reshape(xs.shape)
        f: F32 = (xs - edges[i].astype(np.float32)) / (edges[i + 1] - edges[i]).astype(np.float32)
        return edges, f, _along(r, len(edges) - 1, k, TH)[i, row]

    def strokes(
        n: int,
        w: Range,
        length: Range,
        g: Range,
        soft: Range,
        at: F64 | None = None,
        pk: Range = (0.60, 1.55),
        pw: float = 0.8,
    ) -> F32:
        """n pointed strokes that run with the hairs, the stronger one wins. w width, length, soft: softness of the
        sharper and of the softer edge (mm)"""
        a_set = np.zeros((TH, TW), np.float32)

        def ran(q: Range) -> float:
            return math.exp(r.uniform(math.log(q[0]), math.log(q[1])))

        for _ in range(n):
            ls = ran(length)
            m = int(ls * ky) + 2
            o = int(r.integers(TH))
            q: F64 = np.linspace(0, 1, m)
            c = r.random() * WMM if at is None else float(at[int(r.integers(len(at)))])
            xc = f_all.line(c, (o + np.arange(m) + 0.5) / TH)
            ws: F64 = ran(w) * np.sin(np.pi * q ** r.uniform(*pk)) ** pw
            s0, s1 = soft if r.random() < 0.5 else soft[::-1]
            a_, b_ = int(((xc - ws / 2).min() - s0) * kx) - 1, int(((xc + ws / 2).max() + s1) * kx) + 2
            d: F64 = ((np.arange(a_, b_) + 0.5) / kx)[None] - xc[:, None]
            h = ws[:, None] / 2
            f: F64 = (
                _smooth(-h - s0 * 0.5, -h + s0 * 0.5, d) * (1 - _smooth(h - s1 * 0.5, h + s1 * 0.5, d)) * r.uniform(*g)
            )
            ix = np.ix_((o + np.arange(m)) % TH, np.arange(a_, b_) % TW)
            a_set[ix] = np.maximum(a_set[ix], f)
        return a_set

    bs, fs, vs = level(18.0, 0.36, 7)
    _bt, ft, vt = level(5.2, 0.38, 6)
    _bu, fu, vu = level(1.5, 0.40, 8)
    _ = level(0.62, 0.45, 6)
    dark = strokes(270, (2.4, 9.0), (55, 240), (0.26, 0.52), (0.5, 3.2))
    wedge = strokes(
        n=340,
        w=(1.0, 4.2),
        length=(35, 150),
        g=(0.60, 1.0),
        soft=(0.15, 0.9),
        at=np.r_[bs[:-1] + 1.1, bs[:-1] - 1.1, bs[:-1]],
        pk=(0.45, 0.80),
    )
    light = strokes(230, (1.6, 6.5), (60, 230), (0.4, 1.0), (0.5, 2.6))
    line = np.maximum(
        strokes(190, (0.34, 0.66), (90, 330), (0.65, 1.0), (0.16, 0.22), at=bs[:-1], pw=0.55),
        strokes(170, (0.24, 0.44), (50, 190), (0.45, 0.85), (0.14, 0.18), pw=0.55),
    )

    def peak(f: F32) -> Floats:
        return 1 - np.abs(2 * f - 1) ** 1.15

    teeth = 0.89 * peak(ft) * (0.25 + 0.75 * vt) + 0.11 * peak(fu) * (0.2 + 0.8 * vu)
    for p, cs in (
        (a, (0.5 - 0.5 * dark + 0.5 * light * (1 - dark), line, teeth)),
        (b, (wedge, np.abs(2 * fs - 1), vs)),
    ):
        a_all = (np.clip(np.stack(cs, -1), 0, 1) * 255 + 0.5).astype(np.uint8)[::-1]
        os.makedirs(TEX, exist_ok=True)
        t = f"{p}.{os.getpid()}.tmp.png"
        Image.fromarray(a_all).save(t)
        try:
            os.replace(t, p)
        except OSError:
            os.remove(t)
    return a, b

# ------------------------------------------------------------------ nodes one can calculate with
@final
class Val:
    def __init__(self, g: Net, o: toon.Socket) -> None:
        self.g: Net = g
        self.o: toon.Socket = o

    def __add__(self, b: float | Val) -> Val:
        return self.g.m("ADD", self, b)

    def __radd__(self, b: float) -> Val:
        return self.g.m("ADD", b, self)

    def __sub__(self, b: float | Val) -> Val:
        return self.g.m("SUBTRACT", self, b)

    def __rsub__(self, b: float) -> Val:
        return self.g.m("SUBTRACT", b, self)

    def __mul__(self, b: float | Val) -> Val:
        return self.g.m("MULTIPLY", self, b)

    def __rmul__(self, b: float) -> Val:
        return self.g.m("MULTIPLY", b, self)

    def __neg__(self) -> Val:
        return self.g.m("MULTIPLY", self, -1.0)

    def __truediv__(self, b: float) -> Val:
        return self.g.m("DIVIDE", self, b)

    def __rtruediv__(self, b: float) -> Val:
        return self.g.m("DIVIDE", b, self)

class Ray(NamedTuple):
    """what one ray meets: whether it hits, distance, place, attributes there"""

    hit: Val
    far: Val
    place: Val
    read: list[Val]

type Sample = tuple[Literal["FLOAT", "VECTOR"], str]

@final
class Net:
    def __init__(self, nt: bpy.types.ShaderNodeTree) -> None:
        self.nt: bpy.types.ShaderNodeTree = nt

    def put(self, i: toon.Socket, v: Val | toon.Input) -> None:
        if isinstance(v, Val):
            v = v.o
        if isinstance(v, bpy.types.NodeSocket):
            _ = self.nt.links.new(v, i)
        else:
            bl.put(i, v)

    def n(self, t: str, **kw: bl.Setting) -> bpy.types.Node:
        return setup(self.nt.nodes.new(t), **kw)

    def m(self, op: str, *a: float | Val, clamp: bool = False) -> Val:
        n = self.n("ShaderNodeMath", operation=op, use_clamp=clamp)
        for i, x in enumerate(a):
            self.put(n.inputs[i], x)
        return Val(self, n.outputs[0])

    def v(self, op: str, *a: Val | toon.Tint, k: float | Val | None = None, out: int = 0) -> Val:
        n = self.n("ShaderNodeVectorMath", operation=op)
        for i, x in enumerate(a):
            self.put(n.inputs[i], x)
        if k is not None:
            self.put(n.inputs["Scale"], k)
        return Val(self, n.outputs[out])

    def dot(self, a: Val, b: Val | tuple[float, float, float]) -> Val:
        return self.v("DOT_PRODUCT", a, b, out=1)

    def norm(self, a: Val) -> Val:
        return self.v("NORMALIZE", a)

    def scale(self, a: Val | tuple[float, float, float], k: float | Val) -> Val:
        return self.v("SCALE", a, k=k)

    def add(self, *a: Val) -> Val:
        r = a[0]
        for x in a[1:]:
            r = self.v("ADD", r, x)
        return r

    def sub(self, a: Val, b: Val) -> Val:
        return self.v("SUBTRACT", a, b)

    def cross(self, a: Val | tuple[float, float, float], b: Val) -> Val:
        return self.v("CROSS_PRODUCT", a, b)

    def xyz(self, x: Val, y: Val, z: Val) -> Val:
        n = self.n("ShaderNodeCombineXYZ")
        for i, q in zip(n.inputs, (x, y, z)):
            self.put(i, q)
        return Val(self, n.outputs[0])

    def sep(self, a: Val) -> list[Val]:
        n = self.n("ShaderNodeSeparateXYZ")
        self.put(n.inputs[0], a)
        return [Val(self, o) for o in n.outputs]

    def sat(self, x: Val) -> Val:
        return self.m("MINIMUM", self.m("MAXIMUM", x, 0.0), 1.0)

    def max(self, a: Val, *more: float | Val) -> Val:
        for x in more:
            a = self.m("MAXIMUM", a, x)
        return a

    def min(self, a: Val, b: float | Val) -> Val:
        return self.m("MINIMUM", a, b)

    def abs(self, a: Val) -> Val:
        return self.m("ABSOLUTE", a)

    def pow(self, a: Val, b: float | Val) -> Val:
        return self.m("POWER", a, b)

    def step(self, x: Val, a: float | Val, b: float | Val) -> Val:
        """smooth step from 0 at a to 1 at b (a may be larger than b)"""
        n = self.n("ShaderNodeMapRange", interpolation_type="SMOOTHSTEP")
        self.put(n.inputs["Value"], x)
        self.put(n.inputs["From Min"], a)
        self.put(n.inputs["From Max"], b)
        return Val(self, n.outputs[0])

    def mix(
        self,
        f: float | Val,
        a: Val | str | toon.Colour,
        b: Val | str | toon.Colour,
        mode: str = "MIX",
    ) -> Val:
        n = self.n("ShaderNodeMix", data_type="RGBA", blend_type=mode, clamp_result=False)
        for i, x in ((0, f), (6, a), (7, b)):
            self.put(n.inputs[i], toon.lin(x) if isinstance(x, str) else x)
        return Val(self, n.outputs[2])

    def mix3(self, f: Val, a: Val, b: Val) -> Val:
        n = self.n("ShaderNodeMix", data_type="VECTOR", factor_mode="NON_UNIFORM")
        for i, x in ((1, f), (4, a), (5, b)):
            self.put(n.inputs[i], x)
        return Val(self, n.outputs[1])  # f: one factor per colour channel

    def ramp(self, x: Val, stops: Sequence[tuple[float, str]]) -> Val:
        return Val(self, toon.color_ramp(self.nt, x.o, stops))

    def attr(self, name: str, out: str = "Fac") -> Val:
        n = self.n("ShaderNodeAttribute", attribute_name=name)
        return Val(self, n.outputs[out])

    def uv(self, name: str) -> Val:
        n = self.n("ShaderNodeUVMap", uv_map=name)
        return Val(self, n.outputs[0])

    def tex(self, path: str, uv: Val) -> list[Val]:
        t = self.n("ShaderNodeTexImage", interpolation="Cubic", extension="REPEAT")
        image = bpy.data.images.load(path, check_existing=True)
        _ = setup(t, image=image)
        _ = setup(image.colorspace_settings, name="Non-Color")
        self.put(t.inputs[0], uv)
        q = self.n("ShaderNodeSeparateColor")
        self.put(q.inputs[0], t.outputs[0])
        return [Val(self, o) for o in q.outputs[:3]]

    def prop(self, name: str) -> Val:
        """a number that lives on TOON_KEY"""
        n = self.n("ShaderNodeValue", label=name)
        toon.drive(n.outputs[0], "v", {"v": f'["{name}"]'})
        return Val(self, n.outputs[0])

    def rgb(self, p: str) -> Val:
        n = self.n("ShaderNodeCombineColor")
        for i, k in enumerate("rgb"):
            toon.drive(n.inputs[i], "v", {"v": f'["{p}_{k}"]'})
        return Val(self, n.outputs[0])

    def tag(self, name: str, q: Val) -> None:
        """label a value, so that it is easy to find in the node editor"""
        if q.o.node:
            q.o.node.label = "dbg:" + name

    def ray(self, name: str, pos: Val, way: Val, length: float | Val, attrs: tuple[Sample, ...] = ()) -> Ray:
        """one ray; attrs: what it reads where it hits"""
        r = self.n("ShaderNodeRaycast", name=name)
        self.put(r.inputs["Position"], pos)
        self.put(r.inputs["Direction"], way)
        self.put(r.inputs["Length"], length)
        for kind, k in attrs:
            toon.sample(r, k, kind)
        return Ray(
            hit=Val(self, r.outputs["Is Hit"]),
            far=Val(self, r.outputs["Hit Distance"]),
            place=Val(self, r.outputs["Hit Position"]),
            read=[Val(self, r.outputs[k]) for _, k in attrs],
        )

    def rays(
        self, pos: Val, way: Val, length: Val, step: float, tries: int, name: str
    ) -> tuple[list[tuple[Val, Val, Val]], Val, Val]:
        """follow a ray through whatever lets light pass (attribute _shell > .5). -> [(hit something solid, distance,
        1 if it is hair)], still inside a hull at the end (and whether that hull is hair)"""
        reach: Val | None = None
        last: Val | None = None
        out: list[tuple[Val, Val, Val]] = []
        for k in range(tries):
            hit, d, at, (sh, hr) = self.ray(
                name=f"{name}_{k}",
                pos=pos,
                way=way,
                length=length,
                attrs=(("FLOAT", "_shell"), ("FLOAT", "ishair")),
            )
            hit = hit if reach is None else hit * reach
            sh = self.m("GREATER_THAN", sh, 0.5)
            out.append((hit * (1.0 - sh), d, self.m("GREATER_THAN", hr, 0.5)))
            reach = hit * sh
            last = self.m("GREATER_THAN", hr, 0.5)
            pos = self.add(at, self.scale(way, step))
        assert reach
        assert last
        return out, reach, last

    def feel(
        self, pos: Val, way: Val, length: float, step: float, tries: int, name: str, own: Val
    ) -> list[tuple[Val, Val, Val]]:
        """like rays(), but the locks know each other by the random number each carries (attribute ha.y): the own
        lock, its hull, hair-thin strands and small things marked _shell (chains, beads, drawn lines) let the ray
        pass, the hull of another lock counts as that lock. -> [(hit another lock or anything solid, length of the way
        there, 1 if it is hair)]"""
        go: Val | None = None
        gone: Val | None = None
        hits: list[tuple[Val, Val, Val]] = []
        for k in range(tries):
            hit, d, at, (ha, sh, wd, hr) = self.ray(
                name=f"{name}_{k}",
                pos=pos,
                way=way,
                length=length,
                attrs=(("VECTOR", "ha"), ("FLOAT", "_shell"), ("FLOAT", "wd"), ("FLOAT", "ishair")),
            )
            hit = hit if go is None else hit * go
            gone = d if gone is None else gone + d + step
            hr = self.m("GREATER_THAN", hr, 0.5)
            free = self.max(
                self.m("COMPARE", self.sep(ha)[1], own, 2e-5),
                self.m("GREATER_THAN", sh, 0.5) * self.max(self.m("GREATER_THAN", wd, 0.72), 1.0 - hr),
            )
            hits.append((hit * (1.0 - free), gone, hr))
            go = hit * free
            pos = self.add(at, self.scale(way, step))
        return hits

UP: Final[tuple[float, float, float]] = (0.0, 0.0, 1.0)
# ------------------------------------------------------------------ the shader
# the first rows are those of toon.group(); Jitter, Contact, Term.., SpecSize, SpecColor2 and Core do nothing here and
# are there for scripts that know them by name
SOCK: Final[tuple[tuple[str, str, float | tuple[float, ...]], ...]] = (
    ("Base", "C", (1, 1, 1, 1)),
    ("Shade", "C", (0.6, 0.4, 0.35, 1)),
    ("Threshold", "F", 0.04),
    ("CastScale", "F", 0.62),
    ("RimScale", "F", 1.0),
    ("Spec", "F", 1.0),
    ("SpecColor", "C", (1, 0.62, 0.32, 1)),
    ("SpecSize", "F", 120.0),
    ("Mask", "F", 1.0),
    ("Glow", "F", 0.0),
    ("Normal", "V", (0, 0, 0)),
    ("Jitter", "V", (0, 0, 0)),
    ("HalfWidth", "F", 0.34),
    ("HalfMix", "F", 0.05),
    ("DeepScale", "F", 1.0),
    ("DeepTint", "C", (0.60, 0.48, 0.52, 1)),
    ("Contact", "F", 0.0),
    ("Term", "F", 0.0),
    ("TermColor", "C", (0.89, 0.30, 0.20, 1)),
    ("TermWidth", "F", 0.045),
    ("Hug", "F", 0.10),
    ("RimDepth", "F", 0.150),
    # what only hair has: direction of the hairs, side of the lock, shift noise, slow wave, share of the head form,
    # thinness (ends, edges), softness of the border of light, second band
    ("Along", "V", (0, 0, -1)),
    ("Side", "V", (1, 0, 0)),
    ("Across", "F", 0.0),
    ("Noise", "F", 0.5),
    ("Wave", "F", 0.5),
    ("Head", "F", 0.0),
    ("Thin", "F", 0.0),
    ("Soft", "F", 0.005),
    ("Spec2", "F", 0.60),
    ("SpecColor2", "C", (0.90, 0.22, 0.08, 1)),
    ("Open", "F", 1.0),
    ("Core", "C", (1, 0.80, 0.58, 1)),
    ("Pass", "C", (1.0, 0.42, 0.12, 1)),
    ("Lap", "F", 1.0),
    # painted hair: random number of the lock, fine lines, colour of all lines, teeth (how far points reach), the
    # patches on the crown and their colour in the shade
    ("Own", "F", 0.0),
    ("Line", "F", 0.0),
    ("LineColor", "C", (0.144, 0.024, 0.0086, 1)),
    ("LineLit", "C", (0.27, 0.045, 0.0095, 1)),
    ("Teeth", "F", 0.35),
    ("Ring", "F", 0.0),
    ("SpecShade", "C", (0.60, 0.17, 0.08, 1)),
    ("Inside", "F", 0.0),
    ("Tip", "F", 0.0),
    ("TipLit", "C", (0.88, 0.33, 0.165, 1)),
    ("TipShade", "C", (0.347, 0.135, 0.0865, 1)),
    ("TipGlow", "C", (0.676, 0.267, 0.147, 1)),
    # inner side of a lock beside the face: how much light comes through it from outside | the light on the long hair:
    # 0 one patch on a lock, 1 single threads of uneven length
    ("Glass", "F", 0.0),
    ("Fine", "F", 0.0),
)

def hair_group() -> bpy.types.ShaderNodeTree:
    """painted hair in one shader. Kept from toon.group(): names and order of what the shots reach into (the first
    smooth step fed by N.L, one emission node, the output 'Lit')"""
    if isinstance(old := bl.find(bpy.data.node_groups, "OpusToonHair"), bpy.types.ShaderNodeTree):
        return old
    kl = toon.key_light()
    kl["pxk"] = kl.get("pxk", 0.00030)
    g = bl.shader_group("OpusToonHair")
    kinds = {"C": "NodeSocketColor", "F": "NodeSocketFloat", "V": "NodeSocketVector"}
    for n, t, d in SOCK:
        q = setup(plug(g, n, kinds[t]), default_value=d)
        if n in ("Normal", "Jitter", "Along", "Side"):
            q.hide_value = True
    _ = plug(g, "Shader", "NodeSocketShader", "OUTPUT")
    _ = plug(g, "Lit", "NodeSocketFloat", "OUTPUT")
    gs = Net(g)
    gi = gs.n("NodeGroupInput")
    go = gs.n("NodeGroupOutput")

    def i(k: str) -> Val:
        return Val(gs, gi.outputs[k])

    ls = Val(gs, toon.towards_light(g))
    geo = gs.n("ShaderNodeNewGeometry")
    v = Val(gs, geo.outputs["Incoming"])
    p = Val(gs, geo.outputs["Position"])
    ng = Val(gs, geo.outputs["True Normal"])
    to = gs.sub(gs.xyz(gs.prop("lx"), gs.prop("ly"), gs.prop("lz")), p)
    pt = gs.prop("point")
    ls = gs.norm(gs.add(gs.scale(ls, 1.0 - pt), gs.scale(gs.norm(to), pt)))
    near_ = gs.min(gs.max(gs.pow(0.30 / gs.max(gs.v("LENGTH", to, out=1), 0.02), 1.4), 0.16), 1.12)
    fall = gs.prop("fall")  # a lamp close to her instead of a sun, dying away with the distance (as in toon.group)
    lv = gs.dot(ls, v) + 0.0
    # 1: the light stands behind her. (+0.: sea.toon_waves looks for the first smooth step fed straight by a vector
    # node, that must stay the one of N.L)
    bk = gs.step(lv, 0.10, -0.45)
    key = gs.scale(gs.rgb("key"), 1.0 + (near_ - 1.0) * fall)
    dim = gs.scale(gs.rgb("shade"), 1.0 + (gs.pow(near_, 0.55) - 1.0) * fall)
    hug = gs.min(i("Hug") * (1.0 - bk) + gs.prop("hug"), 0.9)
    ld = gs.norm(gs.add(gs.scale(ls, 1.0 - hug), gs.scale(v, hug)))
    ns = i("Normal")
    s = i("Side")
    ds = i("Along")
    own = i("Own")
    teeth = i("Teeth")
    line = gs.prop("line")
    # ---- light: one clean border, a little ragged where strands end. From behind it only takes the outer sides, from the side of the camera all that is seen of the outer hair
    ndl = gs.dot(ns, ld)
    soft = gs.prop("soft") * 0.25 + i("Soft")
    th = i("Threshold") + gs.prop("bias") - bk * 0.30 - gs.step(lv, 0.50, 0.92) * 0.30
    lit = gs.step(ndl, th - soft, th + soft)
    gs.tag("ndl", ndl)
    gs.tag("lit", lit)
    # ---- cast shadow. Hair on hair: a short ray that never comes in flat (a flat light throws every lock on every other one: fish scales); light shade where the lock above lies close, deep where the gap opens. The mantle of hair itself shades only the hair inside it, on the outside the head form has already decided
    pos = gs.add(p, gs.scale(ng, line * 0.0016 + 0.0003))
    lc = gs.norm(gs.add(ld, gs.scale(ns, gs.max(0.74 - ndl, 0.0))))
    r = gs.feel(pos, lc, 0.026, 0.0004, 3, "LIGHT_RAY", own)
    short = gs.max(
        *[a * h * (0.42 + 0.28 * gs.step(d, 0.0005, 0.0060)) * gs.step(d, 0.0125, 0.0060) for a, d, h in r]
    ) * i("CastScale")
    # Everything that is not hair (flower, bow, hand, wall): three rays 9 mm apart. On the outer hair all three must
    # hit, so thin things and every ragged end drop out and a calm outline stays; inside the mantle (hair and head
    # count there) one hit is enough, so no light leaks in. A ray that meets another lock first goes on once behind
    # it: else the lock would wipe a stripe of light into the shadow of the bow
    inner = i("Inside")
    in_ = gs.step(inner, 0.30, 0.55)
    o1 = gs.norm(gs.cross(UP, ld))
    o2 = gs.cross(ld, o1)
    out_: list[Val] = []
    any_: list[Val] = []
    # _shell 2: walls and cards of light, haze, dust (sea.lets_light): they shade nobody
    for k, (x_, y_) in enumerate(((0.0, 1.0), (0.866, -0.5), (-0.866, -0.5))):
        hit, _, hp_, (ha, hr, sh) = gs.ray(
            name=f"LIGHT_RAY_{k + 3}",
            pos=gs.add(p, gs.scale(ld, 0.010), gs.scale(o1, x_ * 0.0045), gs.scale(o2, y_ * 0.0045)),
            way=ld,
            length=gs.prop("reach"),
            attrs=(("VECTOR", "ha"), ("FLOAT", "ishair"), ("FLOAT", "_shell")),
        )
        hit = hit * gs.m("LESS_THAN", sh, 1.5)
        hr = gs.m("GREATER_THAN", hr, 0.5)
        hit2, _, _, (hr2, sh2) = gs.ray(
            name=f"LIGHT_RAY_{k + 6}",
            pos=gs.add(hp_, gs.scale(ld, 0.0015)),
            way=ld,
            length=gs.prop("reach"),
            attrs=(("FLOAT", "ishair"), ("FLOAT", "_shell")),
        )
        hit2 = hit2 * gs.m("LESS_THAN", sh2, 1.5)
        out_.append(gs.max(hit * (1.0 - hr), hit * hr * hit2 * (1.0 - gs.m("GREATER_THAN", hr2, 0.5))))
        any_.append(hit * (1.0 - hr * gs.m("COMPARE", gs.sep(ha)[1], own, 2e-5)))
    thing = gs.min(gs.min(out_[0], out_[1]), out_[2])
    shut = gs.max(*any_)
    far = thing + (shut - thing) * in_
    shadow = gs.max(short, far)
    _ = toon.named(shadow.o, "SHADOW_LAST")
    gs.tag("short", short)
    gs.tag("far", far)
    cast = shadow * gs.prop("cast")
    gate = gs.m("MULTIPLY", 1.0, 1.0)
    _ = toon.named(gate.o, "GATE")
    veil = bk * inner
    edge_ = gs.max(lit * (1.0 - short * gs.prop("cast")), 1e-4)
    open_ = (1.0 - veil) * (1.0 - far * gs.prop("cast")) * i("Mask") * gate
    # veil: where we look at the mantle of hair from inside, light from behind does not come through. GATE:
    # window.sweep_her lets a front of light travel through her
    lum = edge_ * open_
    # ---- depth: what covers the root of this lock (a ray up the hairs and outwards)
    r = gs.feel(pos, gs.norm(gs.sub(gs.scale(ns, 0.60), gs.scale(ds, 0.85))), 0.024, 0.0004, 2, "NEAR_RAY", own)
    near = gs.max(*[a * gs.step(d, 0.018, 0.0010) for a, d, _ in r]) * i("Lap")
    gs.tag("near", near)
    deep = gs.sat(near * (gs.prop("deep") / 0.55) * i("DeepScale") * i("Mask"))
    shade = gs.mix(1.0, i("Shade"), dim, "MULTIPLY")
    base = gs.mix(1.0, i("Base"), key, "MULTIPLY")
    # light from behind grows paler towards the rim: it only grazes the hair
    base = gs.mix(
        f=gs.step(lv, -0.25, -0.70) * (0.22 + 0.78 * gs.step(gs.dot(ns, v), 0.62, 0.12)),
        a=base,
        b=gs.mix(1.0, base, (1.0, 1.50, 2.50, 1.0), "MULTIPLY"),
    )
    upw = gs.step(gs.sep(ns)[2], -0.75, 0.85)
    hemi = gs.mix(upw, gs.rgb("gnd"), gs.rgb("sky"))
    hemi = gs.scale(hemi, 1.0 / gs.max(gs.dot(hemi, (0.2126, 0.7152, 0.0722)), 0.05))
    amb = gs.prop("amb")
    # the shade takes the sky from above and the floor from below
    shade = gs.scale(
        a=gs.mix(gs.min(amb * 0.30, 1.0), shade, gs.mix(1.0, shade, hemi, "MULTIPLY")),
        k=1.0 + (upw * 0.30 - 0.165) * amb * 0.5,
    )
    half = (
        gs.step(ndl, th - i("HalfWidth") * 2.2, th)
        * gs.min(gs.prop("mid") / 0.42, 1.6)
        * i("HalfMix")
        * (1.0 - cast)
        * i("Mask")
    )
    shade = gs.mix(half, shade, base)  # no second border in the shade, it only grows a little lighter towards the light
    shade = gs.mix(deep * 0.62, shade, gs.mix(1.0, shade, i("DeepTint"), "MULTIPLY"))
    base = gs.mix(deep * 0.52, base, gs.mix(1.0, base, (0.80, 0.60, 0.46, 1.0), "MULTIPLY"))
    # ---- the light goes out in blue first, in red last: a border of light or a thin shade is more saturated than both sides
    col = gs.mix3(
        f=gs.scale(
            gs.xyz(edge_, gs.pow(edge_, 1.0 + 0.9 * (1.0 - in_)), gs.pow(edge_, 1.0 + 1.7 * (1.0 - in_))), open_
        ),
        a=shade,
        b=base,
    )
    skin = gs.step(ndl, -0.30, 0.0)
    tcol = gs.mix(
        f=lum,
        a=gs.mix(1.0, gs.mix(skin, i("TipShade"), i("TipGlow")), dim, "MULTIPLY"),
        b=gs.mix(1.0, i("TipLit"), key, "MULTIPLY"),
    )
    # thin tips over the face: the skin behind them shows through. In the light orange turns into beige; in the shade
    # it depends on the skin behind, lit (TipGlow) or not (TipShade). Painted: real transparency is noise at few
    # samples
    col = gs.mix(i("Tip"), col, tcol)
    # the inner side of the locks round the face: thin hair, light comes through it warm; it is no dark lining
    col = gs.mix(
        f=i("Glass") * (0.60 + 0.30 * gs.step(ndl, 0.25, -0.45)) * gate,
        a=col,
        b=gs.mix(1.0, base, (0.92, 0.72, 0.58, 1.0), "MULTIPLY"),
    )
    # ---- silk: a curtain of round threads. Light from the side or from behind finds a lit side on every lock and on single strands, also where the head form has turned away, and seeps from strand to strand round the head. Off (0) for light from the front
    silk = gs.prop("silk")
    tl = gs.dot(ds, ls)
    thr = gs.m("SQRT", gs.max(1.0 - tl * tl, 0.0))
    xl = i("Across")
    nl = gs.dot(gs.norm(gs.add(gs.scale(ns, 0.50), gs.scale(s, xl * 1.05))), ls) * thr
    pat = gs.sat(teeth * 0.80 + (i("Wave") - 0.5) * 0.90 + 0.22)
    # how many threads are lit: nearly all towards the light, half at the side, one in ten on the far side
    strand = gs.step(pat - (0.50 - 0.46 * nl), -0.09, 0.11)
    sk = (
        silk
        * strand
        * (1.0 - near * 0.60)
        * (1.0 - far * gs.prop("cast") * 0.50)
        * (1.0 - short * 0.45 * gs.prop("cast"))
        * i("Mask")
        * gate
        * (1.0 - lum)
    )
    gs.tag("silk", sk)
    seep = gs.mix(1.0, base, (0.40, 0.21, 0.17, 1.0), "MULTIPLY")
    # what seeps through turns the dark side from brown to a deep red
    col = gs.mix(silk * 0.50 * (1.0 - lum) * (1.0 - deep * 0.7), col, seep)
    away = gs.step(nl, 0.35, -0.75)
    col = gs.mix(
        f=gs.sat(sk * 0.97),
        a=col,
        b=gs.mix(
            f=1.0,
            a=base,
            b=gs.mix(
                f=away * 0.80,
                a=gs.mix(gs.step(pat, 0.35, 0.95), (0.92, 0.76, 0.64, 1.0), (1.10, 1.03, 0.94, 1.0)),
                b=(0.66, 0.42, 0.31, 1.0),
            ),
            mode="MULTIPLY",
        ),
    )
    lum = gs.max(lum, sk * (0.85 - 0.45 * away))
    # ---- light on the hair. Crown: painted patches (Ring), they belong to the head. Long hair: a patch where the hairs bend across the direction half way between eye and light, its ends pointed
    hd = i("Head")
    dry = (1.0 - near * 0.75) * (1.0 - far * gs.prop("cast"))
    hi = gs.mix(lum, gs.mix(1.0, i("SpecShade"), dim, "MULTIPLY"), gs.mix(1.0, i("SpecColor"), key, "MULTIPLY"))
    h1 = i("Ring") * i("Spec") * dry
    hs = gs.norm(gs.add(gs.scale(v, 0.55), gs.scale(ls, 0.45)))
    dn = gs.norm(gs.sub(ds, gs.scale(ns, gs.dot(ds, ns))))
    a2 = gs.dot(dn, hs) + 0.75 * gs.sep(hs)[2] + (i("Wave") - 0.5) * 0.60
    h2 = gs.step(gs.abs(a2) - teeth * 0.08, 0.030, 0.008)
    h2s = gs.step(teeth - (0.40 - 0.16 * i("Wave")), -0.03, 0.20) * gs.step(
        x=gs.abs(a2 + (own - 0.5) * 0.26) - 0.30 * teeth * (0.35 + 0.65 * i("Wave")), a=0.06, b=-0.06
    )
    h2 = (
        (h2 + (h2s - h2) * i("Fine"))
        * gs.step(gs.abs(i("Across")), 0.85, 0.45)
        * (1.0 - hd)
        * i("Spec2")
        * (0.15 + 0.85 * lum)
        * dry
        * i("Open")
    )
    gs.tag("h2", h2)
    col = gs.mix(gs.sat(h1 * 0.80 + h2 * 0.50), col, hi)
    hss = gs.norm(gs.add(gs.scale(v, 0.60), gs.scale(ls, 0.30), gs.scale(UP, 0.42)))
    s3 = gs.abs(gs.dot(dn, hss) + (i("Wave") - 0.5) * 0.34 + (teeth - 0.5) * 0.16)
    band = gs.step(s3, 0.26, 0.05) * (0.20 + 0.80 * gs.step(teeth, 0.15, 0.50))
    hair1 = gs.step(gs.abs(gs.dot(dn, hs) + (i("Wave") - 0.5) * 0.55), 0.20, 0.03) * gs.step(teeth, 0.56, 0.86) * 0.45
    h3 = silk * gs.max(band * (0.25 + 0.75 * lum), hair1 * lum) * dry
    # silk: a band of single shining hairs across the crown, and a few along the length
    col = gs.mix(
        f=gs.sat(h3 * 0.80),
        a=col,
        b=gs.mix(1.0, gs.mix(1.0, i("SpecColor"), (1.10, 1.30, 1.42, 1.0), "MULTIPLY"), key, "MULTIPLY"),
    )
    # ---- light from behind shines through thin ends
    edge = gs.step(gs.abs(gs.dot(ng, v)), 0.62, 0.10)
    thin = gs.sat(gs.max(i("Thin"), edge * 0.55))
    glow = bk * (1.0 - shut) * (1.0 - short) * (1.0 - veil) * thin * thin * i("Open")
    col = gs.mix(1.0, col, gs.scale(gs.mix(1.0, i("Pass"), key, "MULTIPLY"), glow * 0.42), "ADD")
    # ---- lines: fine ones between the strands, and the part of another lock's contour that lies on this lock (its hull is hidden below this surface): a visible point inside a foreign hull belongs to that line
    at = gs.add(p, gs.scale(v, 0.00030))
    go_: Val | None = None
    ed: Val | None = None
    for k in range(3):
        hit, _, hp, (ha, sh, hlb, hr, mt) = gs.ray(
            name=f"EDGE_RAY_{k}",
            pos=at,
            way=v,
            length=0.011,
            attrs=(("VECTOR", "ha"), ("FLOAT", "_shell"), ("VECTOR", "HL"), ("FLOAT", "ishair"), ("FLOAT", "mt")),
        )
        hit = hit * gs.m("GREATER_THAN", sh, 0.5)
        hit = hit if go_ is None else hit * go_
        rtb, idb, tpb = gs.sep(ha)
        xb = gs.sep(hlb)[0]
        rim_ = gs.max(gs.step(gs.abs(xb * 2.0 - 1.0), 0.50, 0.72), gs.m("GREATER_THAN", xb, 1.0))
        e = (
            hit
            * gs.m("GREATER_THAN", hr, 0.5)
            * (1.0 - gs.m("COMPARE", idb, own, 2e-5))
            * rim_
            * gs.step(mt, 0.86, 0.36)
            * gs.step(tpb, 0.0005, 0.010)
            * (0.48 + 0.42 * gs.max(1.0 - gs.step(rtb, 0.02, 0.16), 0.5 + 0.5 * gs.m("SINE", tpb * 95.0 + idb * 39.0)))
        )
        ed = e if ed is None else gs.max(ed, e)
        go_ = hit
        at = gs.add(hp, gs.scale(v, 0.00005))
    assert ed
    gs.tag("edge", ed)
    lcol = gs.mix(
        f=lum * (1.0 - near * 0.6),
        a=gs.mix(1.0, i("LineColor"), dim, "MULTIPLY"),
        b=gs.mix(1.0, i("LineLit"), key, "MULTIPLY"),
    )
    col = gs.mix(gs.sat(gs.max(ed, i("Line"))), col, lcol)
    # ---- rim as in toon.group(): a ray that passes the point sideways and meets nothing behind it; here it catches on single hairs
    w = line * gs.prop("rimw") * 0.0046
    back = gs.scale(v, -1.0)
    front = gs.add(p, gs.scale(v, 0.020))
    sa = gs.norm(gs.sub(ls, gs.scale(v, lv)))
    sd = gs.norm(gs.cross(UP, v))
    sb = gs.sub(sa, gs.scale(sd, 2.0 * gs.dot(sa, sd)))

    def clear(way: Val, name: str) -> Val:
        rs, rc, _ = gs.rays(gs.add(front, gs.scale(way, w)), back, i("RimDepth"), 0.0004, 2, name)
        return 1.0 - gs.sat(gs.max(*[a_ for a_, _, _ in rs], rc))

    e = gs.max(
        clear(sa, "RIM_RAY_A") * gs.step(lv, 0.97, 0.70), clear(sb, "RIM_RAY_B") * gs.step(lv, -0.45, -0.80)
    ) * gs.step(gs.dot(ns, v), 0.96, 0.84)
    rim = e * gs.prop("rim") * i("RimScale") * (0.45 + 0.62 * i("Noise")) * i("Open")
    # warm: it has come through hair
    col = gs.mix(
        f=rim,
        a=col,
        b=gs.mix(0.62, gs.rgb("rim"), gs.mix(1.0, gs.rgb("rim"), (1.0, 0.62, 0.34, 1.0), "MULTIPLY")),
        mode="ADD",
    )
    kick = (
        gs.pow(1.0 - gs.min(gs.abs(gs.dot(ns, v)), 1.0), 1.7)
        * gs.sat(gs.dot(ns, ls) * -1.4 - 0.05)
        * gs.prop("kick")
        * (0.70 + 0.6 * i("Noise"))
        * i("Open")
    )
    col = gs.mix(kick, col, gs.rgb("kick"), "ADD")  # a cold edge on the far side of a single lamp
    em = gs.n("ShaderNodeEmission")
    gs.put(em.inputs[0], col)
    gs.put(em.inputs[1], gs.prop("level") + i("Glow"))
    _ = g.links.new(em.outputs[0], go.inputs["Shader"])
    gs.put(go.inputs["Lit"], lum)
    return g

# ------------------------------------------------------------------ colours: tone 0 (gap) .. .5 (the calm mass) .. 1 (palest bend)
LIT: Final[tuple[tuple[float, str], ...]] = (
    (0.0, "#7F3421"),
    (0.20, "#BC5A38"),
    (0.36, "#D96E45"),
    (0.50, "#E77C4E"),
    (0.62, "#EC8656"),
    (0.80, "#F3966A"),
    (1.0, "#F9AE86"),
)
SHD: Final[tuple[tuple[float, str], ...]] = (
    (0.0, "#5C271A"),
    (0.12, "#7D3722"),
    (0.22, "#8E4129"),
    (0.36, "#A2492C"),
    (0.50, "#B45434"),
    (0.62, "#BB5D3C"),
    (0.80, "#C56946"),
    (1.0, "#D07C5B"),
)
FLAT: Final[float] = 0.80  # share of the roundness of a lock that the shading ignores
# height of the light on the crown (z of the head form's normal): light from behind or from the side 1.650 m, light
# from the front 1.630 m; the camera does not move it
RING: Final[tuple[float, float]] = (0.405, 0.235)
# colour of the tips over the face: hair in the light | hair in the shade before lit skin | before skin in the shade
TIPS: Final[tuple[str, str, str]] = ("#EA9571", "#D98E70", "#9C6454")

def material(
    name: str = "HAIR", threshold: float = 0.17, cast: float = 0.80, rim: float = 1.0, fine: bool = False
) -> bpy.types.Material:
    """fine: single hairs (no strokes, no ends that dissolve)"""
    m = bl.find(bpy.data.materials, name)
    if m:
        return m
    a, b = strand_maps()
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = tree(m)
    nt.nodes.clear()
    gs = Net(nt)
    o = gs.n("ShaderNodeOutputMaterial")
    g = gs.n("ShaderNodeGroup")
    _ = setup(g, node_tree=hair_group())
    g.name = "TOON"
    i = g.inputs
    for k, v in (("Threshold", threshold), ("CastScale", cast), ("RimScale", rim)):
        bl.put(i[k], v)
    bl.put(i["Base"], toon.lin("#E77C4E"))
    # both are fed by the ramps below; other scripts read the plain colour here (peel.tint_attr: colour of her lines
    # in the wire pass)
    bl.put(i["Shade"], toon.lin("#B65534"))
    bl.put(i["SpecColor"], toon.lin("#F9AE82"))
    bl.put(i["SpecShade"], toon.lin("#CF7750"))
    bl.put(i["Pass"], toon.lin("#FF7A3A"))
    bl.put(i["LineColor"], toon.lin("#6E2816"))
    for k, c in zip(("TipLit", "TipGlow", "TipShade"), TIPS):
        bl.put(i[k], toon.lin(c))
    bl.put(i["LineLit"], toon.lin("#96452A"))
    uv = gs.uv("UV")
    stroke, ln, teeth = gs.tex(a, uv)
    wedge, arc, slow = gs.tex(b, uv)
    x, _t, _ = gs.sep(gs.uv("HL"))
    rt, lk, tp = gs.sep(gs.attr("ha", "Vector"))
    wd = gs.attr("wd")
    tone = gs.attr("tone")
    mw = gs.attr("mw")
    rd = gs.attr("rd")
    mx, my, mz = gs.sep(gs.attr("mn", "Vector"))
    # the back of the head is painted with broader strokes than the front, with fewer wedges and fine lines, but one
    # still sees strands
    behind = gs.step(my, 0.15, 0.60)
    wide = gs.tex(a, gs.v("MULTIPLY", uv, (0.55, 0.62, 1.0)))[0]
    # a line thinner than a pixel melts into the tone, strokes grow quiet in the distance
    cam = gs.n("ShaderNodeCameraData")
    px = Val(gs, cam.outputs["View Distance"]) * gs.prop("pxk")
    ln = ln * gs.step(px, 0.0016, 0.0005)
    far_ = 0.35 + 0.65 * gs.step(px, 0.0036, 0.0012)
    # hair hangs: below its widest place the head form counts as upright, and before the face (face) nearly all the
    # way up. So the border of light runs down the strands and does not cut across them at the height of the lashes
    # (one vertical plane 12 mm beside the middle of the face, from root to tip)
    stroke = 0.5 + ((stroke + (wide - stroke) * behind) * (1.0 - wedge * (1.0 - 0.20 * behind)) - 0.5) * far_
    ln = ln * (1.0 - 0.12 * behind)
    # frame of the lock: s across, d along the hair (root to tip). The round of the lock itself is taken back, a lock
    # is a flat band and not a tube
    ge = gs.n("ShaderNodeNewGeometry")
    own = Val(gs, ge.outputs["Normal"])
    tn = gs.n("ShaderNodeTangent", direction_type="UV_MAP", uv_map="UV")
    s = Val(gs, tn.outputs[0])
    d = gs.norm(gs.cross(own, s))
    ph = gs.attr("ph") * FLAT
    # ph: angle between this point's normal and the middle of the lock
    own = gs.sub(gs.scale(own, gs.m("COSINE", ph)), gs.scale(s, gs.m("SINE", ph)))
    h = gs.n("ShaderNodeGroup")
    _ = setup(h, node_tree=toon.head_axes())
    up = Val(gs, h.outputs["Up"])
    face = gs.step(-my, 0.50, 0.82) * gs.step(mw, 0.10, 0.50) * gs.step(mz, 0.82, 0.50)
    w = gs.norm(
        gs.add(
            gs.scale(Val(gs, h.outputs["X"]), mx),
            gs.scale(up, gs.max(mz, 0.0) * (1.0 - 0.65 * face)),
            gs.scale(Val(gs, h.outputs["Front"]), -my),
        )
    )
    own = gs.norm(gs.add(own, gs.scale(up, gs.max(-gs.dot(own, up), 0.0) * mw * 1.2)))
    k = gs.min(0.62 + mw * 0.38, 0.90)
    nf = gs.norm(gs.add(gs.scale(own, 1.0 - k), gs.scale(w, k)))
    inn = gs.step(gs.dot(w, Val(gs, ge.outputs["Incoming"])), -0.08, -0.18)
    n = gs.norm(gs.add(gs.scale(own, 1.0 - k), gs.scale(w, k * (1.0 - 2.0 * inn))))
    inside = gs.max(inn, gs.step(tone, 0.25, 0.60))
    lin = gs.max(gs.step(tone, -0.02, -0.30), inn * gs.step(my, -0.05, -0.22) * gs.step(mw, 0.50, 0.70))
    # inn: we look at the mantle of hair from inside (behind the neck), there the light falls on its inner face
    tone = gs.max(tone, 0.0)
    lq = Val(gs, toon.towards_light(nt))
    vv = Val(gs, ge.outputs["Incoming"])
    form = gs.dot(n, lq)
    sl = gs.dot(s, lq)
    sl = gs.min(gs.max(sl * 1.6, -1.0), 1.0)
    xs = gs.sat(x) * 2.0 - 1.0
    under = gs.step(x, 1.0, 1.04)
    hd = mw / 0.75
    body = gs.step(rt, 0.03, 0.14)
    # tone: calm mass, a little darker at the root and in the depth, strokes, the side of the lock that turns away
    # from the light
    far = gs.step(rt, 0.32, 0.85)
    # the long hair grows deeper below the shoulders, every lock by its own amount (design sheet: #E67A4B on the head,
    # #C16648 at the ends); in the shade it is lighter there than beside the face (#BF6141)
    deep = far * (0.10 + 0.16 * lk) + behind * (
        gs.step(lk, 0.95, 0.05) * 0.15 + gs.step(gs.abs(xs), 0.62, 1.0) * 0.17 * (1.0 - wd)
    )
    tt = (
        0.50
        - deep
        - 0.10 * (1.0 - gs.step(rt, 0.0, 0.10))
        + 0.05 * gs.step(mz, 0.10, 0.34) * hd
        - 0.03 * gs.step(mz, 0.45, 0.80) * hd
        + (stroke - 0.5) * 0.54 * (0.35 + 0.65 * body)
        + (lk - 0.5) * 0.07
        + (slow - 0.5) * 0.09
        + (form - 0.35) * 0.07
        - tone * 0.24
        + (xs * sl * 0.5 - 0.5) * gs.step(gs.abs(xs), 0.70, 0.98) * 0.10
    )
    bleed = gs.step(gs.abs(xs), 0.70, 1.0) * (1.0 - wd * 0.6) * 0.55
    # the shade ebbs over the whole head: a little lighter on the side of the light, much deeper on the side away from
    # it, most when the light stands behind her (measured on five frames: one curve)
    rc = gs.norm(gs.cross(UP, vv))
    sd = gs.dot(nf, rc) * gs.min(gs.max(gs.dot(lq, rc) * 5.0, -1.0), 1.0)
    dk = gs.max(-sd, 0.0)
    ebb = (gs.max(sd, 0.0) * 0.40 - dk * 0.10 - dk * dk * 0.21) * (0.35 + 0.65 * gs.step(gs.dot(lq, vv), -0.30, -0.75))
    gs.tag("ebb", ebb)
    # the light on the crown: hollow on top, points below, a gap between two strands, here and there a strand without
    y = (
        mz
        - RING[0]
        + (RING[0] - RING[1]) * gs.step(gs.dot(lq, vv), -0.10, 0.40)
        - (lk - 0.5) * 0.075
        - (slow - 0.5) * 0.075
    ) * 0.140
    hi_ = 0.0042 + 0.0085 * arc * arc + 0.0015 * teeth
    lo_ = -0.0045 - 0.0110 * teeth
    ring = (
        gs.step(y, lo_ - 0.0011, lo_ + 0.0016)
        * gs.step(y, hi_ + 0.0030, hi_ - 0.0030)
        * (0.66 + 0.34 * gs.step(y, hi_ - 0.002, lo_ + 0.004))
        * gs.max(gs.step(arc, 0.86, 0.58), gs.step(slow, 0.60, 0.80))
        * gs.step(slow, 0.16, 0.34)
        * gs.step(gs.abs(xs), 0.97, 0.82)
        * (1.0 - under)
        * gs.step(mw, 0.30, 0.60)
        * (1.0 - wd)
        * (0.80 + 0.20 * slow)
    )
    # behind there are no patches: single threads catch the light, each at its own height and of its own length,
    # pointed above and below
    yb = (
        mz
        - RING[0]
        + (RING[0] - RING[1]) * gs.step(gs.dot(lq, vv), -0.10, 0.40)
        - (lk - 0.5) * 0.13
        - (slow - 0.5) * 0.12
    ) * 0.140
    up_ = 0.0050 + 0.0190 * teeth * (0.4 + 0.6 * slow)
    dn_ = 0.0080 + 0.0330 * teeth * (0.35 + 0.65 * arc)
    silkb = (
        gs.step(teeth - (0.30 - 0.14 * slow), -0.03, 0.20)
        * gs.step(yb, -dn_ - 0.0050, -dn_ * 0.25)
        * gs.step(yb, up_ + 0.0070, up_ * 0.15)
        * gs.step(gs.abs(xs), 0.97, 0.74)
        * (1.0 - under)
        * gs.step(mw, 0.30, 0.60)
        * (1.0 - wd)
        * (0.62 + 0.38 * slow)
    )
    ring = (ring + (silkb - ring) * gs.step(my, -0.05, 0.45)) * gs.sat(1.0 + ebb * 0.8)
    gs.tag("ring", ring)
    base = gs.ramp(tt, LIT)
    shade = gs.ramp(
        x=tt + deep + far * 0.14 + tone * 0.07 + ebb - (stroke - 0.5) * (0.20 + ebb * 0.9) * (0.35 + 0.65 * body),
        stops=SHD,
    )
    base = gs.mix(bleed, base, gs.mix(1.0, base, (0.97, 0.72, 0.55, 1.0), "MULTIPLY"))
    shade = gs.mix(bleed, shade, gs.mix(1.0, shade, (0.96, 0.74, 0.66, 1.0), "MULTIPLY"))
    # lin: inner side of the locks round the face: light comes through them, they are no dark lining
    shade = gs.mix(lin * 0.40, shade, base)
    gt = (
        gs.sat((0.038 - tp) / 0.036)
        * gs.step(rt, 0.20, 0.34)
        * (0.12 + 0.88 * gs.step(-my, -0.10, 0.35) * gs.step(mw, 0.10, 0.50) * gs.step(gs.abs(mx), 0.56, 0.30))
    )
    # the last centimetres of the fringe over the nose lose their colour (not the short roots at the hairline)
    gs.put(i["Tip"], gt)
    gs.put(
        i=i["Threshold"],
        v=threshold + ((slow - 0.5) * 0.15 + (arc - 0.45) * 0.09) * (1.0 - 0.85 * face) + (teeth - 0.35) * 0.02,
    )
    gs.put(i["Base"], base)
    gs.put(i["Shade"], shade)
    gs.put(i["Normal"], n)
    gs.put(i["Along"], d)
    gs.put(i["Side"], s)
    gs.put(i["Across"], xs * (1.0 - under))
    gs.put(i["Noise"], teeth)
    gs.put(i["Wave"], slow)
    gs.put(i["Head"], hd)
    gs.put(i["Own"], lk)
    gs.put(i["Inside"], inside)
    gs.put(i["Teeth"], teeth)
    gs.put(i["Ring"], ring if not fine else 0.0)
    gs.put(
        i=i["Line"],
        v=ln * 0.86 * body * (1.0 - under) * gs.step(gs.abs(xs), 0.96, 0.86) * gs.step(tp, 0.002, 0.016)
        if not fine
        else 0.0,
    )
    op = (1.0 - gs.step(tone, 0.05, 0.75)) * (0.10 + 0.90 * gs.step(rd, 0.010, 0.060))
    gs.put(i["Open"], op * (1.0 - under))
    gs.put(i["Glass"], lin)
    gs.put(i["Fine"], gs.step(my, -0.05, 0.45))
    gs.put(i["Lap"], gs.step(rt, 0.02, 0.08) * (1.0 - tone * 0.75) * (1.0 - lin * 0.80))
    gs.put(i["Thin"], gs.max(wd * 0.85, gs.step(tp, 0.026, 0.0)))
    # where a lock grows out of the hair below it, it begins as one long point; its tips stay whole
    tr = gs.n("ShaderNodeBsdfTransparent")
    mix = gs.n("ShaderNodeMixShader")
    mt = gs.attr("mt") * gs.step(tp, 0.050, 0.075)
    # mt: 1 inside the hair below, 0 from .8 mm above it. Whole up to .75, then narrowing to one point; its line runs
    # out before
    al = 1.0 - gs.step(gs.abs(xs) + (teeth - 0.35) * 0.22, (1.0 - mt) * 4.4 - 0.03, (1.0 - mt) * 4.4 + 0.04)
    r = gs.n("ShaderNodeRaycast", name="MERGE_RAY")
    vs = Val(gs, ge.outputs["Incoming"])
    gs.put(r.inputs["Position"], gs.add(Val(gs, ge.outputs["Position"]), gs.scale(vs, -0.00005)))
    gs.put(r.inputs["Direction"], gs.scale(vs, -1.0))
    bl.put(r.inputs["Length"], 0.0020)
    # its own ink hull does not count: a thin tip would dissolve into it
    toon.sample(r, "ishair")
    toon.sample(r, "ha", "VECTOR")
    # and nobody looks into a lock from inside
    al = (
        al
        * (
            1.0
            - Val(gs, r.outputs["Is Hit"])
            * gs.m("GREATER_THAN", gs.dot(Val(gs, r.outputs["Hit Normal"]), vs), 0.05)
            * gs.m("GREATER_THAN", Val(gs, r.outputs["ishair"]), 0.5)
            * (1.0 - gs.m("COMPARE", gs.sep(Val(gs, r.outputs["ha"]))[1], lk, 2e-5))
            * gs.m("LESS_THAN", mw, 0.02)
            * gs.step(Val(gs, r.outputs["Hit Distance"]) - teeth * 0.0011, 0.0001, -0.0001)
        )
        * (1.0 - Val(gs, ge.outputs["Backfacing"]))
    )
    gs.put(mix.inputs[0], al if not fine else 1.0)
    _ = nt.links.new(tr.outputs[0], mix.inputs[1])
    _ = nt.links.new(g.outputs[0], mix.inputs[2])
    _ = nt.links.new(mix.outputs[0], o.inputs["Surface"])
    toon.mark(nt)
    return m

def ink(color: str, rust: str = "#6E2816", light: str = "#96452A") -> bpy.types.Material:
    """the material toon.outline() will find under its own name for this colour: backfaces of the hull only. Against
    skin and background `color`, on other hair `rust`. (`light`: rust in full light). The hull knows its own lock
    (ha.y)"""
    name = "LINE_" + color
    m = bl.find(bpy.data.materials, name)
    if m:
        return m
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = tree(m)
    nt.nodes.clear()
    g = Net(nt)
    o = g.n("ShaderNodeOutputMaterial")
    _ = toon.key_light()
    ge = g.n("ShaderNodeNewGeometry")
    lp = g.n("ShaderNodeLightPath")
    p = Val(g, ge.outputs["Position"])
    v = Val(g, ge.outputs["Incoming"])
    _, lk, tp = g.sep(g.attr("ha", "Vector"))
    at = g.add(p, g.scale(v, -0.0002))
    go: Val | None = None
    inner: Val | None = None
    for k in range(2):
        hit, _, hp, (ha, hr) = g.ray(
            name=f"BEHIND_RAY_{k}",
            pos=at,
            way=g.scale(v, -1.0),
            length=0.060,
            attrs=(("VECTOR", "ha"), ("FLOAT", "ishair")),
        )
        hit = hit if go is None else hit * go
        same = g.m("COMPARE", g.sep(ha)[1], lk, 2e-5) * g.m("GREATER_THAN", hr, 0.3)
        e = hit * (1.0 - same) * g.m("GREATER_THAN", hr, 0.3)
        inner = e if inner is None else g.max(inner, e)
        go = hit * same
        at = g.add(hp, g.scale(v, -0.0002))
    assert inner
    # in the light the line is rust, in the shade it takes the colour of the shade
    way = Val(g, toon.towards_light(nt))
    h = g.n("ShaderNodeGroup")
    _ = setup(h, node_tree=toon.head_axes())
    mx, my, mz = g.sep(g.attr("mn", "Vector"))
    w = g.add(
        g.scale(Val(g, h.outputs["X"]), mx),
        g.scale(Val(g, h.outputs["Up"]), mz),
        g.scale(Val(g, h.outputs["Front"]), -my),
    )
    lit = g.step(g.dot(w, way), 0.0, 0.35)
    rt = g.sep(g.attr("ha", "Vector"))[0]
    swell = g.max(1.0 - g.step(rt, 0.02, 0.16), 0.5 + 0.5 * g.m("SINE", tp * 95.0 + lk * 39.0))
    al = (
        g.step(tp, 0.0002, 0.006)
        * (1.0 - inner * (0.10 + 0.42 * (1.0 - swell)))
        * g.step(g.attr("mt") * g.step(tp, 0.050, 0.075), 0.86, 0.36)
    )
    see = g.max(Val(g, lp.outputs["Is Camera Ray"]), Val(g, lp.outputs["Is Glossy Ray"])) * (
        1.0 - Val(g, ge.outputs["Backfacing"])
    )
    em = g.n("ShaderNodeEmission")
    g.put(
        i=em.inputs[0],
        v=g.mix(
            f=1.0,
            a=g.mix(
                f=inner,
                a=g.mix(lit, color, g.mix(1.0, color, (1.30, 1.35, 1.5, 1.0), "MULTIPLY")),
                b=g.mix(lit, rust, light),
            ),
            b=g.mix(lit, g.rgb("shade"), g.rgb("key")),
            mode="MULTIPLY",
        ),
    )
    g.put(em.inputs[1], g.min(g.prop("level"), 1.0))
    tr = g.n("ShaderNodeBsdfTransparent")
    mx_ = g.n("ShaderNodeMixShader")
    g.put(mx_.inputs[0], see * al)
    _ = nt.links.new(tr.outputs[0], mx_.inputs[1])
    _ = nt.links.new(em.outputs[0], mx_.inputs[2])
    _ = nt.links.new(mx_.outputs[0], o.inputs["Surface"])
    toon.mark(nt)
    return m
