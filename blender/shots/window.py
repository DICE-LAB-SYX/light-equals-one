from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import hashlib
import math
import os
from pathlib import Path
import sys
import time
from typing import TYPE_CHECKING, Final, Literal, NamedTuple, final

from blender.lib.kit import arch_plane, banner, cloth_mat, column_mesh, rib_mesh, wind
from blender.lib.opus_lib import area, empty, lin, obj, ocean, pbr, spot, sun
from blender.shots import cathedral, nave_geo, nave_mat, window2d
from blender.shots.ndsl import Arg, G, Num, X, attach, geonodes, shader
from char.lib import rig as char_rig, toon
from common import bl
from common.bl import Struct, driver, lamp, material_cycles, picked, put, scene, setup, tree
from common.kinds import F32, F64, Bools, Floats, Ints, Row, Vec, xyz
from common.paths import ROOT
from common.say import say

import bmesh
import bpy
from mathutils import Euler, Matrix, Quaternion, Vector
import numpy as np

if TYPE_CHECKING:
    from char.lib.anim import Actor, Reaching
    from char.lib.face import Track as FaceTrack

WIN_R: Final[float] = 13.0
WIN: Final[tuple[float, float, float]] = (0.0, 232.0, 20.6)
HERO: Final[int] = window2d.HERO_I

@dataclass(slots=True, frozen=True)
class Steps:
    """Round steps: radius of the landing, how many there are, tread and rise of each."""

    r0: float
    n: int
    tread: float
    rise: float

    @property
    def foot(self) -> float:
        return self.r0 + self.tread * self.n

# round steps in front of the window
STEP: Final[Steps] = Steps(r0=11.0, n=12, tread=1.45, rise=0.17)

def step_z(y: float, x: float = 0.0) -> float:
    """height of the steps at a point"""
    r = math.hypot(x - WIN[0], y - WIN[1])
    k = math.ceil((r - STEP.r0) / STEP.tread - 1e-6)
    return max(0.0, STEP.rise * (STEP.n + 1 - max(0, k))) if r < STEP.foot else 0.0

# where she sits in S15 / S16
_SEAT_Y: Final[float] = WIN[1] - STEP.r0 - STEP.tread * (STEP.n - 1.55)
SEAT: Final[tuple[float, float, float]] = (0.0, _SEAT_Y, step_z(_SEAT_Y))

# ------------------------------------------------------------------ mesh tools
# petal space, unit R -> metres, faces -Y
type Face = tuple[int, ...]
# outline of a moulding: (to the right of the path or radius, towards the nave)
type Profile = Sequence[tuple[float, float]]

class Solid(NamedTuple):
    verts: F64
    faces: list[Face]

def mesh(
    name: str,
    vs: Row | Sequence[Row],
    fs: Sequence[Face],
    mats: Sequence[bpy.types.Material] = (),
    mi: list[int] | None = None,
    smooth: bool | list[bool] | None = None,
    attrs: dict[str, F64] | None = None,
    uv: F64 | None = None,
    recalc: bool = True,
) -> bpy.types.Mesh:
    me = bpy.data.meshes.new(name)
    me.from_pydata(np.asarray(vs, float).tolist(), [], [tuple(map(int, f)) for f in fs])
    me.update()
    if recalc:
        bm = bmesh.new()
        bm.from_mesh(me)
        _ = bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
        bm.to_mesh(me)
        bm.free()
    for m in mats:
        _ = me.materials.append(m)
    if mi is not None:
        bl.fill(me.polygons, "material_index", np.asarray(mi, np.int32))
    if smooth is not None:
        bl.fill(me.polygons, "use_smooth", np.broadcast_to(np.asarray(smooth, bool), (len(me.polygons),)).copy())
    for k, v in (attrs or {}).items():
        if v.ndim == 1:
            bl.layer(me, k, "FLOAT", "POINT").data.foreach_set("value", v.astype("f4"))
        else:
            bl.layer(me, k, "FLOAT_VECTOR", "POINT").data.foreach_set("vector", v.astype("f4").ravel())
    if uv is not None:
        _unwrap(me, uv.astype("f4")[_corners(me)])
    me.update()
    return me

def _corners(me: bpy.types.Mesh) -> Ints:
    """Return the vertex of every corner."""
    li = np.empty(len(me.loops), np.int32)
    bl.read(me.loops, "vertex_index", li)
    return li

def _unwrap(me: bpy.types.Mesh, uv: F64 | F32) -> None:
    """Give every corner its place in the picture."""
    bl.fill(bl.uv(me, "UV"), "uv", uv.astype("f4").ravel())

def join(parts: Sequence[Solid]) -> Solid:
    vs: list[F64] = []
    fs: list[Face] = []
    n = 0
    for v, f in parts:
        vs.append(v)
        fs += [tuple(i + n for i in q) for q in f]
        n += len(v)
    return Solid(np.concatenate(vs), fs)

def sweep(ps: F64, prof: Profile, closed: bool = False, mitre: float = 2.4) -> Solid:
    """profile (u to the right of the path, v towards the nave) along a path in petal space"""
    pr = np.asarray(prof, float)
    d = np.diff(np.concatenate([ps, ps[:1]]) if closed else ps, axis=0)
    d /= np.hypot(*d.T)[:, None] + 1e-12
    nr = np.stack([d[:, 1], -d[:, 0]], 1)
    a, b = (np.roll(nr, 1, 0), nr) if closed else (np.concatenate([nr[:1], nr]), np.concatenate([nr, nr[-1:]]))
    m = a + b
    m /= np.hypot(*m.T)[:, None] + 1e-12
    nn = m / np.maximum((m * b).sum(1), 1 / mitre)[:, None]
    q: F64 = ps[:, None] + nn[:, None] * pr[None, :, :1]
    n, k = len(ps), len(pr)
    vs = np.stack([q[..., 0], -np.broadcast_to(pr[None, :, 1], (n, k)), q[..., 1]], -1).reshape(-1, 3)
    fs: list[Face] = [
        (i * k + j, i * k + (j + 1) % k, ((i + 1) % n) * k + (j + 1) % k, ((i + 1) % n) * k + j)
        for i in range(n if closed else n - 1)
        for j in range(k)
    ]
    if not closed:
        fs += [tuple(range(k)), tuple((n - 1) * k + j for j in range(k))[::-1]]
    return Solid(vs, fs)

def lathe(
    prof: Profile, seg: int = 256, a0: float = 0.0, a1: float = 2 * math.pi, axis: Literal["Y", "Z"] = "Y"
) -> Solid:
    """profile (r,v) round the window axis (or round Z for the steps: v is then the height)"""
    full = abs(a1 - a0 - 2 * math.pi) < 1e-6
    a_all = np.linspace(a0, a1, seg, endpoint=not full)
    pr = np.asarray(prof, float)
    k = len(pr)
    r, v = pr[:, 0], pr[:, 1]
    c, s = np.cos(a_all)[:, None], np.sin(a_all)[:, None]
    vs = (
        np.stack([r * c, np.broadcast_to(-v, (len(a_all), k)), r * s], -1)
        if axis == "Y"
        else np.stack([r * c, r * s, np.broadcast_to(v, (len(a_all), k))], -1)
    )
    fs: list[Face] = [
        (i * k + j, i * k + (j + 1) % k, ((i + 1) % seg) * k + (j + 1) % k, ((i + 1) % seg) * k + j)
        for i in range(seg if full else seg - 1)
        for j in range(k)
    ]
    return Solid(vs.reshape(-1, 3), fs)

def dome(c: tuple[float, float, float], r: float, h: float, seg: int = 16, rings: int = 5) -> Solid:
    vs: list[tuple[float, float, float]] = []
    fs: list[Face] = []
    for j in range(rings - 1):
        a = math.pi / 2 * j / (rings - 1)
        vs += [
            (
                c[0] + r * math.cos(a) * math.cos(2 * math.pi * i / seg),
                -(c[2] + h * math.sin(a)),
                c[1] + r * math.cos(a) * math.sin(2 * math.pi * i / seg),
            )
            for i in range(seg)
        ]
    vs.append((c[0], -(c[2] + h), c[1]))
    for j in range(rings - 2):
        fs += [
            (j * seg + i, j * seg + (i + 1) % seg, (j + 1) * seg + (i + 1) % seg, (j + 1) * seg + i) for i in range(seg)
        ]
    fs += [((rings - 2) * seg + i, (rings - 2) * seg + (i + 1) % seg, (rings - 1) * seg) for i in range(seg)]
    return Solid(np.array(vs), fs)

def blob(c: tuple[float, float, float], r: float, h: float, seed: int = 0, seg: int = 40, rings: int = 6) -> Solid:
    """a drop of solder: flat, no two alike"""
    q = np.random.default_rng(seed)
    w = (
        1
        + 0.16 * np.sin(np.arange(seg) * 2 * math.pi / seg * 2 + q.random() * 6.28)
        + 0.10 * np.sin(np.arange(seg) * 2 * math.pi / seg * 3 + q.random() * 6.28)
        + 0.03 * np.sin(np.arange(seg) * 2 * math.pi / seg * 7 + q.random() * 6.28)
    )
    vs: list[tuple[float, float, float]] = []
    for j in range(rings):
        a = math.pi / 2 * j / (rings - 1)
        k = math.cos(a) ** 0.8 if j < rings - 1 else 0.02
        vs += [
            (
                c[0] + r * k * w[i] * math.cos(2 * math.pi * i / seg),
                -(c[2] + h * math.sin(a) * (1 + 0.15 * (w[i] - 1))),
                c[1] + r * k * w[i] * math.sin(2 * math.pi * i / seg),
            )
            for i in range(seg)
        ]
    fs: list[Face] = [
        (j * seg + i, j * seg + (i + 1) % seg, (j + 1) * seg + (i + 1) % seg, (j + 1) * seg + i)
        for j in range(rings - 1)
        for i in range(seg)
    ]
    fs.append(tuple(range((rings - 1) * seg, rings * seg)))
    return Solid(np.array(vs), fs)

@dataclass(slots=True, frozen=True)
class Places:
    """What nave_mat needs to know about a mesh. Per vertex: distance to joints, edges, hollows, height over the floor
    (hz), dl; per face: a number for every stone; metres as uv (made from the shape if it is missing)."""

    jd: float | F64 = 9.0
    ed: float | F64 = 0.2
    cv: float | F64 = 0.0
    hz: float | F64 = 18.0
    dl: float = 4.0
    bid: F64 | None = None
    uv: F64 | None = None

def ring_places(prof: Profile, seg: int, stones: int, k: float = 1.0, seed: int = 1) -> Places:
    """places for a lathe of `seg` steps that is made of `stones` stones"""
    pr = np.asarray(prof, float)
    m = len(pr)
    st = seg // stones
    i = np.arange(seg)
    d = np.minimum(i % st, st - i % st) * (2 * math.pi / seg)
    jd = (d[:, None] * np.abs(pr[:, 0])[None] * k).ravel()
    r = np.random.default_rng(seed).random(stones)
    hol = np.clip(-(convex(pr[::-1])[::-1] - convex(pr)), 0, 1)
    return Places(
        jd=jd, ed=np.tile(convex(pr) * 0.9, seg), cv=np.tile(hol * 0.8, seg), bid=np.repeat(r[(i // st) % stones], m)
    )

def path_places(ps: F64, prof: Profile, k: float = 1.0, seed: int = 1, step: float = 1.5) -> Places:
    """places for a sweep along the closed path ps with stones about `step` metres long"""
    qs = np.asarray(ps, float) * k
    q = np.r_[0, np.cumsum(np.hypot(*np.diff(np.concatenate([qs, qs[:1]]), axis=0).T))]
    ls = float(q[-1])
    c = max(3, round(ls / step))
    js = np.unique([int(np.argmin(np.abs(q[:-1] - ls * (j + 0.35) / c))) for j in range(c)])
    a = np.abs(q[:-1][:, None] - q[js][None])
    jd = np.minimum(a, ls - a).min(1)
    pr = np.asarray(prof, float)
    m = len(pr)
    r = np.random.default_rng(seed).random(len(js))
    hol = np.clip(-(convex(pr[::-1])[::-1] - convex(pr)), 0, 1)
    return Places(
        jd=np.repeat(jd, m),
        ed=np.tile(convex(pr) * 0.9, len(qs)),
        cv=np.tile(hol * 0.8, len(qs)),
        bid=np.repeat(r[(np.searchsorted(js, np.arange(len(qs)), side="right") - 1) % len(js)], m),
    )

def bar2(p0: F64, p1: F64, prof: Profile) -> Solid:
    return sweep(np.linspace(p0, p1, 2), prof)

# ------------------------------------------------------------------ materials
def img(path: str, cs: str = "Non-Color") -> bpy.types.Image:
    im = bpy.data.images.load(path, check_existing=True)
    _ = setup(im.colorspace_settings, name=cs)
    return im

def bump(g: G, h: X, strength: float = 1.0) -> X:
    return g.call("ShaderNodeBump", {"Strength": strength, "Distance": 1.0, "Height": h})

def is_shadow(g: G) -> X:
    return g.path("Is Shadow Ray")

def convex(prof: F64) -> F64:
    """0..1 for every point of a closed profile: how much it is an outer edge"""
    a = prof - np.roll(prof, 1, 0)
    b = np.roll(prof, -1, 0) - prof
    a /= np.linalg.norm(a, axis=1, keepdims=True) + 1e-9
    b /= np.linalg.norm(b, axis=1, keepdims=True) + 1e-9
    turn = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
    area = (prof[:, 0] * np.roll(prof[:, 1], -1) - np.roll(prof[:, 0], -1) * prof[:, 1]).sum()
    return np.clip(np.sign(area) * turn * 1.3, 0, 1)

PLAIN: Final[Places] = Places()

def aged(me: bpy.types.Mesh, places: Places = PLAIN) -> bpy.types.Mesh:
    """gives a mesh what nave_mat needs"""
    n = len(me.vertices)

    def f(x: float | F64) -> F32:
        return np.broadcast_to(np.asarray(x, float), (n,)).astype("f4")

    a = np.stack([f(places.jd), f(places.cv), f(places.ed)], 1)
    bl.layer(me, "A", "FLOAT_VECTOR", "POINT").data.foreach_set("vector", a.ravel())
    a = np.stack([f(places.dl), f(places.hz), f(0)], 1)
    bl.layer(me, "B", "FLOAT_VECTOR", "POINT").data.foreach_set("vector", a.ravel())
    m = len(me.polygons)
    b = np.zeros(m) if places.bid is None else places.bid
    bl.layer(me, "bid", "FLOAT", "FACE").data.foreach_set("value", b.astype("f4"))
    if "UV" not in me.uv_layers:
        li = _corners(me)
        _unwrap(me, _metres(me, li) if places.uv is None else places.uv[li])
    return me

def _metres(me: bpy.types.Mesh, corners: Ints) -> F32:
    """Lay every face flat along the axis it looks to most."""
    m = len(me.polygons)
    vs = np.empty(len(me.vertices) * 3, "f4")
    bl.read(me.vertices, "co", vs)
    ns = np.empty(m * 3, "f4")
    bl.read(me.polygons, "normal", ns)
    lt = np.empty(m, np.int32)
    bl.read(me.polygons, "loop_total", lt)
    k = np.repeat(np.abs(ns.reshape(-1, 3)).argmax(1), lt)
    p = vs.reshape(-1, 3)[corners]
    return np.where((k == 0)[:, None], p[:, [1, 2]], np.where((k == 1)[:, None], p[:, [0, 2]], p[:, [0, 1]]))

# ------------------------------------------------------------------ values that follow a property of an object
def follow(
    owner: Struct, path: str, source: bpy.types.Object, prop: str, name: str = "v", times: float | None = None
) -> None:
    """Let a value be what a property of an object is (times a constant), now and in every frame."""
    d = driver(owner, path)
    v = d.variables.new()
    v.name = name
    v.type = "SINGLE_PROP"
    v.targets[0].id = source
    v.targets[0].data_path = prop
    d.expression = name if times is None else f"{times}*{name}"

def followed(g: G, source: bpy.types.Object, prop: str, label: str) -> X:
    """Return a number that is what a property of an object is."""
    x = g.val(0, label)
    follow(x.s, "default_value", source, prop)
    return x

def _prop(g: G, o: bpy.types.Object, k: str) -> X:
    return followed(g, o, f'["{k}"]', k)

class Sheet(NamedTuple):
    """What a mouth-blown sheet of glass looks like at a point."""

    thickness: X
    cords: X
    bubbles: X
    dirt: X

class Tint(NamedTuple):
    """The glass at a point: colour it lets through, brightness, warm front of the flood, flash of the whole pane, how
    far the amber has come, cords."""

    colour: X
    light: X
    front: X
    flash: X
    flood: X
    cords: X

@final
class Glass:
    """Real slabs: the front refracts and reflects, the back is a light box seen through the glass (no noise, any
    brightness), and what is really
    behind the pane shows through as well. State comes from the object colour: r amber 0..1 (floods from the letters
    outwards), g red, b flash, alpha = gain."""

    def __init__(self, see: float, engrave: float, relief: float, root: bpy.types.Object) -> None:
        self.see: float = see
        self.engrave: float = engrave
        self.relief: float = relief
        self.root: bpy.types.Object = root
        self.atlas: str = window2d.atlas()
        self._sheets: dict[G, Sheet] = {}
        self.front: bpy.types.Material = self.make_front()
        self.back: bpy.types.Material = self.make_back()
        self.side: bpy.types.Material = self.make_back(side=True)

    def prop(self, g: G, k: str) -> X:
        """number from the window's empty (Window.root[k]), animatable"""
        return _prop(g, self.root, k)

    def coords(self, g: G) -> tuple[X, X, X]:
        p = g.tc("Object")
        rnd = g.attr("rnd", out="Vector")
        return p, rnd, p + rnd * 41.0

    def state(self, g: G) -> tuple[X, X, X, X]:
        n = g.node("ShaderNodeObjectInfo")
        c = n.outputs["Color"]
        sc = g.node("ShaderNodeSeparateColor")
        _ = g.link(c, sc.inputs[0])
        r, gg, b = (X(g, o) for o in sc.outputs)
        return r, gg, b, X(g, n.outputs["Alpha"])

    def flood(self, g: G, p: X, q: X, a: X) -> tuple[X, X]:
        """0..1 amber has reached this point; second value: the bright front"""
        d = g.len(p * (1.0, 0.0, 1.0)) * g.attr("fr", out=2)
        w = g.noise(q, 3.2, 3, 0.55)
        x = a * 1.55 - 0.12 - d * 0.92 - (w - 0.5) * 0.42
        return g.step(0.0, 0.16, x), g.exp((x - 0.05) * (x - 0.05) * -90.0)

    def sheet(self, g: G, p: X, rnd: X) -> Sheet:
        """mouth-blown sheet (nave_tex.glass), cut at another place and angle for every pane -> thickness -1..1,
        cords, bubbles, dirt"""
        if g not in self._sheets:
            u, v = g.rot2(p.x, p.z, g.floor(rnd.x * 1.999) * 1.5708 + (rnd.y - 0.5) * 0.9)
            at = g.xyz(u * (1 / 2.048) + rnd.y * 3.0, v * (1 / 2.048) + rnd.z * 5.0, 0.0)
            th, co, bu, di = nave_mat.img4(g, "glass", at)
            self._sheets[g] = Sheet(th, co, bu, di)
        return self._sheets[g]

    def streaks(self, g: G, p: X, rnd: X) -> tuple[X, X, X]:
        """thickness of hand-made glass: thick and thin side of the sheet, clouds, long reams, fine cords; the cords
        alone; the thickness of the sheet 0..1"""
        th, co, _b, _d = self.sheet(g, p, rnd)
        side = (p.x * (rnd.x - 0.5) + p.z * (rnd.z - 0.5)) * 0.55
        return g.clamp(1.16 + 0.70 * th + side * 0.85 - 0.10 * co, 0.42, 2.3), co, th * 0.5 + 0.5

    def seeds(self, g: G, p: X, rnd: X) -> tuple[X, X]:
        """air trapped in the glass: a bright lens inside a thin dark skin -> (coverage, light -1..1)"""
        b = self.sheet(g, p, rnd).bubbles
        return g.step(0.0, 0.10, b), g.step(0.55, 1.0, b) * 0.85 - g.step(0.0, 0.12, b) * g.step(0.62, 0.30, b) * 0.80

    def tint(self, g: G, p: X, rnd: X, q: X) -> Tint:
        a, r, fls, gain = self.state(g)
        base = g.attr("tint", out="Color")
        t, co, _st = self.streaks(g, p, rnd)
        ed = g.attr("ed", out=2)
        t = t + (1.0 - ed) * 0.48

        def pw(c: Arg, k: X) -> X:
            n = g.node("ShaderNodeSeparateColor")
            g.put(n.inputs[0], c)
            red, green, blue = (g.pow(X(g, o), k) for o in n.outputs)
            return g.call("ShaderNodeCombineColor", {0: red, 1: green, 2: blue})

        amb = pw(base, t)
        red = pw((*window2d.linear_rgb(window2d.RED).tolist(), 1.0), t * 0.55 + 0.30)
        dark = g.mix((0.020, 0.013, 0.009, 1.0), amb, 0.10)
        fl, fr = self.flood(g, p, q, a)
        col = g.mix(g.mix(dark, red, r), amb, fl)
        lum = gain * g.mix(r * 0.80 + 0.0, 1.0, fl)
        return Tint(colour=col, light=lum, front=fr * fls, flash=fls, flood=fl, cords=co)

    def room(self, g: G, rnd: X, n: X) -> X:
        """what a pane on the drawing table mirrors: a tall studio window with bars, bent by the glass. Every pane
        sits a little crooked in its lead, so the picture breaks from pane to pane"""
        r = g.reflect(g.scale(g.geo("Incoming"), -1.0), g.norm(n + (rnd - (0.5, 0.5, 0.5)) * (0.085, 0.0, 0.085)))
        q = g.max(r.y * -1.0, 0.08)
        a, b = r.x / q, r.z / q
        u = a * (1 / 1.30) + 0.22
        u = g.abs(u - g.floor(u) - 0.5)
        _ = g.abs(u * 4.6 - 1.0)
        w = g.step(0.215, 0.195, u) * g.step(0.020, 0.034, u)
        v = b * (1 / 0.46) + 0.30
        v = g.abs(v - g.floor(v) - 0.5)
        w = w * g.step(0.488, 0.462, v) * g.step(-0.34, -0.30, b) * g.step(1.75, 1.55, b)
        return w * (1.15 + 0.35 * b) + 0.13 * g.step(0.6, -0.8, b)

    def make_back(self, side: bool = False) -> bpy.types.Material:
        m, g, done = shader("W_GLASS_SIDE" if side else "W_GLASS_BACK")
        p, rnd, q = self.coords(g)
        col, lum, front, fls, fl, co = self.tint(g, p, rnd, q)
        w = g.geo("Position")
        rr = g.len((w - WIN) * (1.0 / WIN_R, 1.0 / WIN_R, 1.0 / WIN_R))
        air = g.noise(w * (1.0, 0.0, 1.0), 0.085, 3, 0.55, w=g.frame() * 0.006)
        heart = g.mix(1.42, 0.86, g.clamp(rr))
        l_ = lum * heart * (0.62 + 0.76 * air) * (0.80 + 0.42 * rnd.y)
        b, sh = self.seeds(g, p, rnd)
        ca = g.noise(q * (1.0, 0.0, 1.0), 1.15, 2, 0.5, w=rnd.z * 5.0, dist=0.8)
        ca = g.pow(1.0 - g.abs(ca * 2.0 - 1.0), 7.0) * g.step(0.35, 0.75, air)
        # bubbles and cords are small lenses in front of the light
        l_ = l_ * (1.0 + b * sh * 1.25 + co * 0.24 + ca * 0.42)
        pa = self.prop(g, "paper")
        hot = g.mix((1.0, 0.70, 0.30, 1.0), (1.0, 0.50, 0.10, 1.0), pa)
        e = g.emission(col, l_ * (0.34 if side else 1.0))
        # the warm-up stays close to amber: many panes turn within a second, none may strobe
        e = g.addsh(e, g.emission(hot, (front * g.mix(1.5, 0.62, pa) + fls * fls * 0.22 * fl) * (0.4 if side else 1.0)))
        thru = g.call(
            t="ShaderNodeBsdfRefraction",
            ins={"Color": g.mix((0, 0, 0, 1), col, self.see), "Roughness": 0.0, "IOR": 1.45},
        )
        sh_ = g.addsh(e, thru)
        material_cycles(m).emission_sampling = "NONE"
        return done(g.mixsh(is_shadow(g), sh_, g.transparent(col)))

    def make_front(self) -> bpy.types.Material:
        _m, g, done = shader("W_GLASS_FRONT")
        p, rnd, q = self.coords(g)
        a, _r, fls, gain = self.state(g)
        fl, _fr = self.flood(g, p, q, a)
        uv = g.call("ShaderNodeUVMap")
        im = img(self.atlas)

        def tex(du: float | None, dv: float) -> X:
            n = g.node(
                t="ShaderNodeTexImage", image=im, interpolation="Cubic" if du is None else "Linear", extension="CLIP"
            )
            g.put(n.inputs[0], uv if du is None else g.bi("ADD", uv, (du, dv, 0.0)))
            return g.call("ShaderNodeSeparateColor", {0: X(g, n.outputs[0])})

        d = tex(None, 0) - 0.5
        e = 1.6 / window2d.CELL
        gx = tex(e / window2d.COLS, 0.0) - tex(-e / window2d.COLS, 0.0)
        gy = tex(0.0, e / window2d.ROWS) - tex(0.0, -e / window2d.ROWS)
        bo = g.clamp(nave_mat.fp(g) * 5.6, 0.0, 0.075)
        # far away the strokes get a little stronger, hairlines would break up
        tm = g.step(-0.035, 0.045, d + bo) * self.engrave * g.step(44.0, 20.0, g.cam())
        # relief in metres: slow swell, reams, orange peel, V-cut letters
        wav = g.noise(q, 0.62, 2, 0.5) * 0.055
        th, cord, bub, _dr = self.sheet(g, p, rnd)
        ream = th * 0.0040 + cord * 0.0005
        peel = bub * 0.0016
        cut = g.clamp((d + 0.02) * 3.2) * 0.0065 * self.engrave
        nb = bump(g, (wav + ream * 0.42 + peel) * self.relief - cut)
        nr = bump(g, (wav * 0.35 + ream * 0.7 + peel * 0.6) * self.relief - cut * 0.6)
        f = g.call("ShaderNodeFresnel", {0: 1.52, 1: nb})
        pa = self.prop(g, "paper")
        room = self.room(g, rnd, nb)
        ng = g.geo("True Normal")
        ed = g.attr("ed", out=2)
        bev = g.step(0.12, 0.02, g.abs(ed - 0.42) - 0.13)
        fl_ = g.clamp(0.62 + 1.7 * (ng.x * -0.45 + ng.z * 0.89), 0.22, 1.9)
        # dirt sits where the lead holds the pane
        grime = (1.0 - ed) * g.step(0.30, 0.72, g.noise(q, 5.5, 4, 0.62) + 0.18)
        refr = g.call(
            t="ShaderNodeBsdfRefraction",
            ins={
                "Color": g.scale(
                    v=g.mix((1.0, 1.0, 1.0, 1.0), g.call("ShaderNodeCombineColor", {0: fl_, 1: fl_, 2: fl_}), bev),
                    k=1.0 - 0.60 * grime,
                ),
                "Roughness": 0.0,
                "IOR": 1.45,
                "Normal": nr,
            },
        )
        glo = g.call("ShaderNodeBsdfGlossy", {"Color": (1, 1, 1, 1), "Roughness": 0.045, "Normal": nb})
        # on paper the room is drawn, not traced: one path in twenty-five that hits it is grain for the denoiser
        body = g.addsh(g.mixsh(f * (1.0 - pa), refr, glo), g.emission((1.0, 0.97, 0.93, 1), f * room * pa))
        # letters: dark patina on lit glass, pale cut on dark glass, a bright and a dark flank
        lit = g.clamp((gx * -0.55 + gy * 0.83) * 7.0)
        sha = g.clamp((gx * 0.55 - gy * 0.83) * 7.0)
        on = fl * g.clamp(gain * 1.4 + self.prop(g, "paper"))
        pale = g.mix((0.30, 0.24, 0.18, 1), (0.030, 0.011, 0.004, 1), on)
        ign = g.exp((a - 0.16) * (a - 0.16) * -160.0) * g.step(0.0, 0.02, a)
        lett = g.addsh(
            a=g.call("ShaderNodeBsdfDiffuse", {0: pale}),
            b=g.addsh(
                a=g.emission((1.0, 0.86, 0.62, 1), lit * g.mix(0.30, 0.10, on) + 0.012 * (1.0 - on)),
                b=g.emission((1.0, 0.88, 0.62, 1), fls * (3.2 * ign + 0.30 * g.step(0.55, 0.15, a))),
            ),
        )
        film_ = grime * (1.0 - tm)
        body = g.mixsh(film_ * 0.20, body, g.call("ShaderNodeBsdfDiffuse", {0: (0.17, 0.145, 0.115, 1), 1: 0.5}))
        body = g.mixsh(tm * (1.0 - 0.35 * sha * 0), body, lett)
        return done(g.mixsh(is_shadow(g), body, g.transparent((0.97, 0.97, 0.97, 1))))

def metal(
    name: str,
    col: str | tuple[float, ...],
    rough: float = 0.32,
    met: float = 1.0,
    wear: float = 0.0,
    bump_: float = 0.0,
) -> bpy.types.Material:
    m, g, done = shader(name)
    p = g.tc("Object")
    n = g.noise(p, 2.6, 6, 0.62)
    n2 = g.noise(p, 17.0, 4, 0.6)
    b = g.node("ShaderNodeBsdfPrincipled")
    worn = (*(x * (1 - wear) for x in lin(col)[:3]), 1.0)
    g.put(b.inputs["Base Color"], g.mix(worn, lin(col), g.step(0.35, 0.65, n)))
    put(b.inputs["Metallic"], met)
    g.put(b.inputs["Roughness"], rough * (0.75 + 0.5 * n2))
    if bump_:
        g.put(b.inputs["Normal"], bump(g, n2 * 0.004 * bump_ + n * 0.012 * bump_))
    if met >= 1.0:
        a = g.node("ShaderNodeAttribute", attribute_name="glow", attribute_type="OBJECT")
        put(b.inputs["Emission Color"], lin("#FFB454"))
        g.put(b.inputs["Emission Strength"], X(g, a.outputs[2]))
        material_cycles(m).emission_sampling = "NONE"
    return done(X(g, b.outputs[0]))

def stone_mat(name: str = "W_STONE") -> bpy.types.Material:
    """limestone of the house (nave_mat): the mesh must have been through aged()"""
    if name == "W_STEP":
        return nave_mat.limestone(
            name=name,
            cols=("#E0D3BF", "#F2EADC", "#D2CABE", "#DFC9A8"),
            soot=None,
            damp=0.52,
            wet=False,
            streak=0.30,
            value=1.04,
        )
    return nave_mat.limestone(
        name=name, cols=("#D9C9B1", "#EEE3D2", "#CDC4B7", "#DCC39F"), soot=None, damp=0.0, wet=False, streak=0.75
    )

# ------------------------------------------------------------------ the window
LEAD_F: Final[Profile] = [
    (-0.0046, -0.0085),
    (-0.0046, 0.0060),
    (-0.0038, 0.0088),
    (-0.0015, 0.0104),
    (0.0012, 0.0100),
    (0.0024, 0.0070),
    (0.0024, -0.0085),
]

def halfround(a: float, h: float, lo: float = -0.0075) -> list[tuple[float, float]]:
    return [
        (-a, lo),
        (-a, h * 0.45),
        (-a * 0.78, h * 0.78),
        (-a * 0.34, h),
        (a * 0.34, h),
        (a * 0.78, h * 0.78),
        (a, h * 0.45),
        (a, lo),
    ]

def ridge(a: float, h0: float, h1: float) -> list[tuple[float, float]]:
    return [(-a, h0), (-a * 0.8, h1), (a * 0.8, h1), (a, h0)]

STONE_P: Final[Profile] = [
    (0.0024, -0.030),
    (0.0024, 0.0100),
    (0.0040, 0.0135),
    (0.0044, 0.0225),
    (0.0058, 0.0260),
    (0.0063, 0.0370),
    (0.0080, 0.0430),
    (0.0098, 0.0440),
    (0.0098, -0.030),
]

def bract(r0: float = 0.565, r1: float = 0.962, w: float = 0.0290, n: int = 34) -> Solid:
    """slender pointed blade of gold that fills the gap between a long petal (axis 0) and the short one next to it
    (+15 degrees), as the third layer of the flower"""
    r = np.linspace(r0, r1, n)
    tip = window2d.KIND["S"].tip
    f = np.arctan2(window2d.half("L", r), r)
    g = 2 * window2d.ALPHA - np.arctan2(np.where(r < tip, window2d.half("S", np.minimum(r, tip)), 0.0), r)
    m = (f + g) / 2
    free = np.maximum(r * (g - f) / 2 - 0.0145, 0.0004)
    u = (r - r0) / (r1 - r0)
    h = np.minimum(free * 0.86, w * np.sin(math.pi * u**0.72) ** 0.80 + 2e-4)
    c = np.stack([np.sin(m), np.cos(m)], 1) * r[:, None]
    q = np.stack([np.cos(m), -np.sin(m)], 1)
    edges: list[tuple[F64, F64]] = [
        (c - q * h[:, None], np.full(n, 0.0130)),
        (c, 0.0150 + h * 0.62),
        (c + q * h[:, None], np.full(n, 0.0130)),
        (c, np.full(n, 0.0060)),
    ]
    vs = np.stack([np.stack([p[:, 0], -v, p[:, 1]], 1) for p, v in edges], 1).reshape(-1, 3)
    fs: list[Face] = [
        (i * 4 + j, i * 4 + (j + 1) % 4, (i + 1) * 4 + (j + 1) % 4, (i + 1) * 4 + j)
        for i in range(n - 1)
        for j in range(4)
    ]
    return Solid(vs, fs)

def blade_places(vs: F64, k: float) -> F64:
    """what the goldsmith needs to know at every point of a bract: 0 edge .. 1 ridge, metres along, half width in
    metres"""
    v = vs.reshape(-1, 4, 3) * k
    al = np.r_[0, np.cumsum(np.linalg.norm(np.diff(v[:, 1], axis=0), axis=1))]
    hw = np.linalg.norm((v[:, 0] - v[:, 2])[:, [0, 2]], axis=1) / 2
    return np.stack([np.tile([0.0, 1.0, 0.0, 0.0], len(v)), np.repeat(al, 4), np.repeat(hw, 4)], 1)

# how the window stands at the beginning; in "flaw" the pane in the middle is red, in "one_dark" it is dark
type Mood = Literal["lit", "dark", "red", "flaw", "one_dark"]

class Glow(NamedTuple):
    """State of a pane, as it is kept in the colour of its object."""

    amber: float
    red: float
    flash: float
    gain: float

class View(NamedTuple):
    place: Vector
    target: Vector
    up: Vector

def _first_glow(mood: Mood, i: int, gain: float) -> Glow:
    if mood == "flaw":
        mood = "red" if i == HERO else "lit"
    elif mood == "one_dark":
        mood = "dark" if i == HERO else "lit"
    return Glow(amber=float(mood == "lit"), red=float(mood == "red"), flash=0.0, gain=gain)

def rose_window(
    state: Mood = "lit",
    loc: Vec = WIN,
    r: float = WIN_R,
    see: float = 1.0,
    engrave: float = 1.0,
    relief: float = 1.0,
    tracery: bool = True,
    core: bool = True,
    shadows: bool = False,
    gain: float = 1.0,
    seed: int = 56,
    warmth: float = 1.0,
) -> Window:
    """core=False: the heart stands open (a way out)"""
    root = empty("WINDOW", loc)
    root["paper"] = 0.0
    w = Window(root, r, Glass(see, engrave, relief, root), window2d.tints(seed, warmth), shadows)
    w.build_panes(seed)
    w.build_leads(tracery)
    if tracery:
        w.build_tracery()
    if core:
        w.build_core()
    else:
        for o in w.panes[window2d.PETALS :]:
            for c in list(o.users_collection):
                c.objects.unlink(o)
    w.settle(state, gain)
    return w

@final
class Window:
    """The rose window in the house: 128 panes in their leads and stones, and what can happen to them."""

    def __init__(self, root: bpy.types.Object, r: float, glass: Glass, tint: F64, shadows: bool) -> None:
        self.radius: float = r
        self.loc: Vector = root.location.copy()
        self.names: list[str] = window2d.names()
        self.tint: F64 = tint
        self.root: bpy.types.Object = root
        self.glass: Glass = glass
        self.shadows: bool = shadows
        self.gold: bpy.types.Material = nave_mat.gilding("W_GOLD")
        self.black: bpy.types.Material = nave_mat.lead("W_LEAD")
        self.stone: bpy.types.Material = stone_mat()
        self.panes: list[bpy.types.Object] = []
        self.golds: list[bpy.types.Object] = []
        self.home: list[Vector] = []
        self.state: list[Glow] = []

    # ---- building
    def _add(self, name: str, me: bpy.types.Mesh, rot: float = 0.0) -> bpy.types.Object:
        o = obj(name, me, parent=self.root)
        o.rotation_euler = (0, rot, 0)
        o.visible_shadow = self.shadows
        return o

    def _part(
        self, name: str, shape: Solid, mat: bpy.types.Material, smooth: bool = False, places: Places = PLAIN
    ) -> bpy.types.Mesh:
        return aged(mesh(name, shape.verts * self.radius, shape.faces, (mat,), smooth=smooth), places)

    def build_panes(self, seed: int) -> None:
        """24 petals x 5 rings, 8 in the heart"""
        rng = np.random.default_rng(seed + 1)
        zf, zs, zb, bw = 0.0066, 0.0024, -0.0062, 0.0064
        for i in range(128):
            cx, cy, sd = window2d.frame_of(i)
            ps = window2d.inset(window2d.soften(window2d.pane_poly(window2d.key(i)), 0.0036, 0.0044), 0.0032)
            c = np.array([cx, cy])
            n = len(ps)
            b_ = bw * (1.35 if i >= window2d.PETALS else 1.0)
            k = min(1.0, window2d.inradius(ps) * 0.80 / (b_ + 0.011))
            far = float(np.hypot(*(ps - c).T).max())
            rings = [
                (0, zb, 0),
                (0, zs, 0),
                (b_ * 0.45 * k, zs + (zf - zs) * 0.72, 0.30),
                (b_ * k, zf, 0.55),
                ((b_ + 0.005) * k, zf, 0.80),
                ((b_ + 0.011) * k, zf, 1.0),
            ]
            rims: list[F64] = []
            es: list[F64] = []
            fs: list[Face] = []
            mi: list[int] = []
            for d, z, ed in rings:
                qs = (window2d.inset(ps, d) if d else ps) - c
                rims.append(np.stack([qs[:, 0], np.full(n, -z), qs[:, 1]], 1))
                es.append(np.full(n, ed))
            for a in range(5):
                fs += [(a * n + j, a * n + (j + 1) % n, (a + 1) * n + (j + 1) % n, (a + 1) * n + j) for j in range(n)]
                mi += [2 if a == 0 else 0] * n
            fs += [tuple(range(n))[::-1], tuple(5 * n + j for j in range(n))]
            mi += [1, 0]
            vs = np.concatenate(rims)
            uv = np.stack(
                [
                    (vs[:, 0] / sd + 0.5 + i % window2d.COLS) / window2d.COLS,
                    (vs[:, 2] / sd + 0.5 + i // window2d.COLS) / window2d.ROWS,
                ],
                1,
            )
            r = rng.random(3)
            m = len(vs)
            me = mesh(
                name=f"pane{i:03d}",
                vs=vs * self.radius,
                fs=fs,
                mats=(self.glass.front, self.glass.back, self.glass.side),
                mi=mi,
                smooth=[0 < a < 5 for a in range(5) for _ in range(n)] + [False, False],
                attrs={
                    "ed": np.concatenate(es),
                    "fr": np.full(m, 1 / (self.radius * far * 1.18)),
                    "rnd": np.tile(r, (m, 1)),
                    "tint": np.tile(self.tint[i], (m, 1)),
                },
                uv=uv,
            )
            th = window2d.angle(i)
            o = self._add(f"PANE{i:03d}", me, th)
            x, y = window2d.place(i, np.array([[cx, cy]]))[0]
            o.location = (self.radius * x, 0, self.radius * y)
            o["i"] = i
            o["name_"] = self.names[i]
            self.panes.append(o)

    def build_leads(self, tracery: bool) -> None:
        """lead net and gold line of a long and of a short petal, twelve times each"""
        net: dict[str, tuple[bpy.types.Mesh, bpy.types.Mesh, bpy.types.Mesh]] = {}
        for kd in "LS":
            pp = window2d.petal_path(kd)
            arcs = [window2d.cross_line(kd, j) for j in range(4)]
            ms = [window2d.meet(kd, j) for j in range(4)]
            blobs = (
                [blob((sx * x, y, 0.0086), 0.0068, 0.0023, int(x * 9e4) + sx + 7) for x, y in ms for sx in (-1, 1)]
                + [blob((0, window2d.KIND[kd].cuts[j] + 0.0002, 0.0082), 0.0052, 0.0021, j + 3) for j in (1, 2, 3)]
                + [blob((0, window2d.KIND[kd].cuts[0], 0.0086), 0.0084, 0.0024, 5)]
            )
            vf = join([sweep(pp, LEAD_F, True)] + [sweep(q, halfround(0.0034, 0.0096)) for q in arcs] + blobs)
            le = self._part("LEAD" + kd, vf, self.black)
            nb = sum(len(b.verts) for b in blobs)
            sol = np.zeros(len(vf.verts))
            sol[-nb:] = 1
            nf = sum(len(b.faces) for b in blobs)
            sf = np.zeros(len(vf.faces), bool)
            sf[-nf:] = True
            bl.fill(le.polygons, "use_smooth", sf)
            bl.layer(le, "sol", "FLOAT", "POINT").data.foreach_set("value", sol.astype("f4"))
            gds = [
                sweep(pp, [(-0.0012, 0.0098), (-0.0009, 0.0112), (0.0004, 0.0112), (0.0007, 0.0098)], True),
                sweep(
                    ps=pp,
                    prof=[(0.0024, 0.0085), (0.0024, 0.0128), (0.0031, 0.0140), (0.0040, 0.0132), (0.0042, 0.0085)],
                    closed=True,
                ),
            ] + [sweep(q, ridge(0.0008, 0.0094, 0.0108)) for q in arcs]
            gds += [dome((sx * x, y, 0.0088), 0.0046, 0.0046, 20, 6) for x, y in ms for sx in (-1, 1)] + [
                dome((0, window2d.KIND[kd].cuts[0], 0.0088), 0.0058, 0.0056, 24, 7)
            ]
            net[kd] = (
                le,
                self._part("GOLDLINE" + kd, join(gds), self.gold, smooth=True),
                self._part(
                    name="SPLAY" + kd,
                    shape=sweep(pp, STONE_P, True, 3.4),
                    mat=self.stone,
                    places=path_places(pp, STONE_P, self.radius, seed=ord(kd)),
                ),
            )
        for p in range(24):
            a = 2 * math.pi * p / 24
            le, gd, sp = net[window2d.kind(p)]
            _ = self._add(f"LEAD{p:02d}", le, a)
            o = self._add(f"GOLD{p:02d}", gd, a)
            o["glow"] = 0.0
            self.golds.append(o)
            if tracery:
                _ = self._add(f"SPLAY{p:02d}", sp, a)

    def build_tracery(self) -> None:
        """upright noses between the petals, pointed bracts, spears over the short petals, outer ring"""
        a = window2d.ALPHA
        dv = np.array([math.sin(a), math.cos(a)])
        up = np.array([0.0, 1.0])
        b1 = bract()
        b2 = Solid(b1.verts * [-1, 1, 1], [q[::-1] for q in b1.faces])  # a gap on either side of a long petal
        nose = self._part("NOSE", bar2(dv * 0.286, dv * 0.560, halfround(0.0042, 0.0530, 0.036)), self.black)
        line = self._part(
            name="NOSELINE",
            shape=join(
                [
                    bar2(dv * 0.289, dv * 0.556, ridge(0.0012, 0.0528, 0.0548)),
                    dome((math.sin(a) * 0.560, math.cos(a) * 0.560, 0.0400), 0.0085, 0.0110, 24, 7),
                ]
            ),
            mat=self.gold,
            smooth=True,
        )
        br = self._part("BRACT", join([b1, b2]), nave_mat.gilding("W_BLADE", blade=True))
        blades = np.concatenate([blade_places(b1.verts, self.radius)] * 2).astype("f4")
        bl.layer(br, "lf", "FLOAT_VECTOR", "POINT").data.foreach_set("vector", blades.ravel())
        sr = self._part("SPEAR", bar2(up * 0.835, up * 1.012, halfround(0.0036, 0.0440, 0.0080)), self.black)
        sg = self._part(
            name="SPEARG",
            shape=join(
                [
                    bar2(up * 0.838, up * 1.010, ridge(0.0011, 0.0438, 0.0456)),
                    dome((0, 0.828, 0.0230), 0.0088, 0.0150, 24, 7),
                ]
            ),
            mat=self.gold,
            smooth=True,
        )
        for p in range(24):
            t = 2 * math.pi * p / 24
            for n, me in (
                (("NOSE", nose), ("NLINE", line), ("BRACT", br))
                if p % 2 == 0
                else (("NOSE", nose), ("NLINE", line), ("SPEAR", sr), ("SPEARG", sg))
            ):
                _ = self._add(f"{n}{p:02d}", me, t)
        ring = [
            (1.008, -0.036),
            (1.008, 0.030),
            (1.0165, 0.036),
            (1.0175, 0.053),
            (1.030, 0.061),
            (1.046, 0.061),
            (1.051, 0.071),
            (1.069, 0.071),
            (1.075, 0.058),
            (1.092, 0.051),
            (1.092, -0.036),
        ]
        places = ring_places(ring, 384, 24, self.radius)
        _ = self._add("RING", self._part("RING", lathe(ring, 384), self.stone, places=places))
        _ = self._add(
            name="RINGG",
            me=self._part(
                name="RINGG",
                shape=join(
                    [
                        lathe([(1.0215, 0.0565), (1.0235, 0.0625), (1.0265, 0.0625), (1.0285, 0.0565)], 384),
                        lathe([(1.0780, 0.0540), (1.0800, 0.0600), (1.0840, 0.0590), (1.0860, 0.0520)], 384),
                    ]
                ),
                mat=self.gold,
                smooth=True,
            ),
        )
        _ = self._add(
            name="STUDS",
            me=self._part(
                name="STUDS",
                shape=join(
                    [
                        dome(
                            c=(
                                math.sin(2 * math.pi * (k + 0.5) / 96) * 1.060,
                                math.cos(2 * math.pi * (k + 0.5) / 96) * 1.060,
                                0.0700,
                            ),
                            r=0.0058,
                            h=0.0056,
                            seg=12,
                            rings=4,
                        )
                        for k in range(96)
                    ]
                ),
                mat=self.gold,
                smooth=True,
            ),
        )

    def build_core(self) -> None:
        """the heart: stone ring, lead net, and in the middle the frame of the upright lancet, the cursor"""
        r0, r1 = window2d.RH, window2d.R0
        hub = [
            (r0 - 0.0004, -0.036),
            (r0 - 0.0004, 0.0135),
            (r0 + 0.0050, 0.0180),
            (r0 + 0.0060, 0.0300),
            (r0 + 0.0120, 0.0380),
            (r1 - 0.0140, 0.0400),
            (r1 - 0.0065, 0.0360),
            (r1 - 0.0040, 0.0240),
            (r1 - 0.0040, -0.036),
        ]
        places = ring_places(hub, 192, 12, self.radius, 3)
        _ = self._add("HUB", self._part("HUB", lathe(hub, 192), self.stone, places=places))
        turn = np.linspace(0, -2 * math.pi, 145)[:-1]
        rim = np.stack([np.sin(turn), np.cos(turn)], 1) * r0
        hl = window2d.heart_leads()
        lan, lea = hl[0][0], [q for q, cl in hl if not cl]
        _ = self._add(
            name="HEARTLEAD",
            me=self._part(
                name="HEARTLEAD",
                shape=join(
                    [
                        sweep(
                            ps=rim,
                            prof=[
                                (-0.0046, -0.0085),
                                (-0.0046, 0.0060),
                                (-0.0036, 0.0100),
                                (0.0, 0.0112),
                                (0.0040, 0.0100),
                                (0.0040, -0.0085),
                            ],
                            closed=True,
                        ),
                        sweep(lan, halfround(0.0052, 0.0140), True),
                    ]
                    + [sweep(q, halfround(0.0036, 0.0098)) for q in lea]
                ),
                mat=self.black,
            ),
        )
        _ = self._add(
            name="HEARTGOLD",
            me=self._part(
                name="HEARTGOLD",
                shape=join(
                    [
                        lathe(
                            prof=[
                                (r0 + 0.0005, 0.0120),
                                (r0 + 0.0010, 0.0165),
                                (r0 + 0.0030, 0.0182),
                                (r0 + 0.0048, 0.0165),
                                (r0 + 0.0052, 0.0120),
                            ],
                            seg=192,
                        ),
                        lathe(
                            prof=[
                                (r0 + 0.0190, 0.0385),
                                (r0 + 0.0200, 0.0425),
                                (r0 + 0.0230, 0.0425),
                                (r0 + 0.0240, 0.0385),
                            ],
                            seg=192,
                        ),
                        sweep(lan, [(-0.0030, 0.0126), (-0.0022, 0.0168), (0.0022, 0.0168), (0.0030, 0.0126)], True),
                    ]
                    + [sweep(q, ridge(0.0009, 0.0096, 0.0111)) for q in lea]
                ),
                mat=self.gold,
                smooth=True,
            ),
        )
        _ = self._add(
            name="HUBSTUDS",
            me=self._part(
                name="HUBSTUDS",
                shape=join(
                    [
                        dome(
                            c=(
                                math.sin(2 * math.pi * (k + 0.5) / 48) * (r0 + 0.0310),
                                math.cos(2 * math.pi * (k + 0.5) / 48) * (r0 + 0.0310),
                                0.0390,
                            ),
                            r=0.0034,
                            h=0.0036,
                            seg=12,
                            rings=4,
                        )
                        for k in range(48)
                    ]
                ),
                mat=self.gold,
                smooth=True,
            ),
        )

    # ---- states
    def settle(self, mood: Mood, gain: float) -> None:
        """Give every pane its first state and remember its place."""
        self.state = [_first_glow(mood, i, gain) for i in range(128)]
        for o, c in zip(self.panes, self.state):
            o.color = c
        self.home = [o.location.copy() for o in self.panes]

    def key(
        self,
        i: int,
        f: float,
        amber: float | None = None,
        red: float | None = None,
        flash: float | None = None,
        gain: float | None = None,
    ) -> None:
        """state of pane i on frame f; only the channels you name are keyed"""
        o = self.panes[i]
        c = list(o.color)
        for k, v in enumerate((amber, red, flash, gain)):
            if v is not None:
                c[k] = v
        o.color = c
        for k, v in enumerate((amber, red, flash, gain)):
            if v is not None:
                _ = o.keyframe_insert("color", index=k, frame=f)

    def turn(self, i: int, f: int, dur: int = 9, flash: float = 1.0, gain: float | None = None) -> None:
        """passed: letters ignite on f, amber floods the pane, a warm flash dies away"""
        self.key(i, f - 1, amber=0.0, flash=0.0, red=self.panes[i].color[1])
        self.key(i, f, amber=0.10, flash=flash, red=self.panes[i].color[1])
        self.key(i, f + max(1, dur * 0.30), amber=0.42, flash=flash)
        self.key(i, f + dur * 0.70, amber=0.92, flash=flash * 0.35, gain=gain)
        self.key(i, f + dur, amber=1.0, red=0.0, flash=flash * 0.12, gain=gain)
        self.key(i, f + dur * 1.9, flash=0.0, gain=gain)

    def heart(self, level: float, frame: float | None = None, hero: float = 1.25) -> None:
        """brightness of the eight panes in the heart (1 = like the petals); the lancet a little more"""
        for i in range(window2d.PETALS, 128):
            v = level * (hero if i == HERO else 1.0)
            if frame is None:
                c = list(self.panes[i].color)
                c[3] = v
                self.panes[i].color = c
            else:
                self.key(i, frame, gain=v)

    def retint(self, i: int, col: str | F64) -> None:
        """another glass colour for one pane (hex, or linear rgb)"""
        me = bl.mesh(self.panes[i])
        c = np.array(lin(col)[:3] if isinstance(col, str) else col, "f4")
        bl.layer_of(me, "tint").data.foreach_set("vector", np.tile(c, len(me.vertices)))
        self.tint[i] = c

    def complete(self, p: int, f: int, level: float = 3.0, tau: float = 5.0) -> None:
        """petal p is whole on frame f: its gold line flashes"""
        o = self.golds[p]
        for t in (-1, 0, 1, 2, 4, 7, 11, 16):
            o["glow"] = 0.0 if t < 0 else float(level * math.exp(-t / tau)) if t < 16 else 0.0
            _ = o.keyframe_insert('["glow"]', frame=f + t)

    # ---- places and directions
    def at(self, i: int) -> Vector:
        return self.loc + self.home[i]

    def _dir(self, i: int, v: tuple[float, float]) -> Vector:
        a = window2d.angle(i)
        return Vector((v[0] * math.cos(a) + v[1] * math.sin(a), 0, -v[0] * math.sin(a) + v[1] * math.cos(a)))

    def up(self, i: int) -> Vector:
        """up of the letters"""
        return self._dir(i, window2d.reading(i)[1])

    def right(self, i: int) -> Vector:
        """the way the letters run (in a petal along its axis)"""
        return self._dir(i, window2d.reading(i)[0])

    def out(self, i: int) -> Vector:
        """from the centre of the window outwards"""
        return self._dir(i, (0.0, 1.0))

    def view(
        self,
        i: int,
        dist: float = 5.0,
        side: float = 0.0,
        rise: float = 0.0,
        look: tuple[float, float] = (0, 0),
        roll: float = 0.0,
    ) -> View:
        """camera in front of pane i, upright in the direction of its letters. side/rise: position in metres along the
        text and across it; look: aim, same axes"""
        c = self.at(i)
        r, u = self.right(i), self.up(i)
        ro = math.radians(roll)
        return View(
            place=c + Vector((0, -dist, 0)) + r * side + u * rise,
            target=c + r * look[0] + u * look[1],
            up=u * math.cos(ro) + r * math.sin(ro),
        )

    def fly(
        self,
        i: int,
        f: int,
        start: tuple[float, float, float] = (1.5, -7.0, -2.0),
        spin: tuple[float, float, float] = (50, 20, -35),
        dur: int = 9,
        arc: float = 0.6,
        recoil: float = 0.035,
    ) -> None:
        """the pane comes through the air and locks on frame f. start: offset from its place along (text, towards the
        nave = negative, up of the letters), metres; spin: degrees left to turn at the start"""
        o = self.panes[i]
        home = self.home[i].copy()
        th = window2d.angle(i)
        r, u = self.right(i), self.up(i)
        off = r * start[0] + Vector((0, start[1], 0)) + u * start[2]
        o.rotation_mode = "QUATERNION"
        q0 = Euler((0, th, 0)).to_quaternion()
        ax = Vector((spin[0], spin[1], spin[2]))
        an = math.radians(ax.length)
        ax = ax.normalized() if ax.length else Vector((1, 0, 0))
        side_ = bl.cross(off, Vector((0, 0, 1))).normalized()
        for k in range(-dur - 1, 9):
            v = max(0.0, min(1.0, -k / dur))
            w = v**1.25 * (1 - 0.18 * math.sin(math.pi * v))
            dy = recoil * math.exp(-k / 1.6) * math.cos(k * 2.0) if k >= 0 else 0.0
            p = home + off * w + side_ * (arc * math.sin(math.pi * v) * v) + Vector((0, dy * (1 if k else 0.4), 0))
            q = Quaternion(ax, an * v**1.15) @ q0
            if k == -1:
                p = home + off * min(w, 0.085)
                q = Quaternion(ax, an * 0.05) @ q0
            o.location = p
            o.rotation_quaternion = q
            _ = o.keyframe_insert("location", frame=f + k)
            _ = o.keyframe_insert("rotation_quaternion", frame=f + k)
            if k == -1:
                o.location = home
                o.rotation_quaternion = q0
                _ = o.keyframe_insert("location", frame=f - 0.30)
                _ = o.keyframe_insert("rotation_quaternion", frame=f - 0.30)
        o.hide_render = True
        _ = o.keyframe_insert("hide_render", frame=f - dur - 2)
        o.hide_render = False
        _ = o.keyframe_insert("hide_render", frame=f - dur - 1)
        linear(o)

def linear(o: bpy.types.Object | bpy.types.Curve) -> None:
    """straight interpolation between keys (every frame is keyed)"""
    for fc in bl.fcurves(o):
        if fc.data_path != "hide_render":
            for k in fc.keyframe_points:
                k.interpolation = "LINEAR"

def cam_key(
    cam: bpy.types.Object,
    f: int,
    loc: Vec,
    look: Vec,
    up: Vec = (0, 0, 1),
    lens: float | None = None,
    focus: float | None = None,
) -> None:
    """camera with a free up vector, keyed on f"""
    at = Vector(xyz(loc))
    z = (at - Vector(xyz(look))).normalized()
    x = bl.cross(Vector(xyz(up)), z).normalized()
    y = bl.cross(z, x)
    q = Matrix((xyz(x), xyz(y), xyz(z))).transposed().to_quaternion()
    cam.rotation_mode = "QUATERNION"
    if q.dot(cam.rotation_quaternion) < 0:
        q.negate()
    cam.location = at
    cam.rotation_quaternion = q
    _ = cam.keyframe_insert("location", frame=f)
    _ = cam.keyframe_insert("rotation_quaternion", frame=f)
    if lens:
        bl.lens(cam).lens = lens
        _ = bl.lens(cam).keyframe_insert("lens", frame=f)
    if focus:
        dof = bl.lens(cam).dof
        dof.use_dof = True
        dof.focus_distance = focus
        _ = dof.keyframe_insert("focus_distance", frame=f)

def box_mesh(name: str, size: tuple[float, float, float], mat: bpy.types.Material) -> bpy.types.Mesh:
    bm = bmesh.new()
    _ = bmesh.ops.create_cube(bm, size=1)
    _ = bmesh.ops.scale(bm, vec=size, verts=list(bm.verts))
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    _ = me.materials.append(mat)
    return me

# ------------------------------------------------------------------ the light that falls through the window
# who gets the light: everything, only the air, everything but the air, or only her drawing
type Catcher = Literal["all", "haze", "things", "her"]
# a number that may change from frame to frame, and a place that may
type Track = float | Callable[[int], float] | None
type Place = Vec | Callable[[int], Vec]

def _then(place: Place, f: int) -> Vector:
    return Vector(xyz(place(f) if callable(place) else place))

@final
class Projector:
    """A lamp behind the window that carries the window as a slide, so haze, floor, columns, dust and she herself get
    the same coloured pattern.
    src: position of the lamp (function of frame allowed); far away = parallel light. picture: path or list of paths
    (sequence from frame f0).
    roll(f): turns the pattern (radians); gain(f): brightness 0..1.. ; radius: size of the lamp (softness). on: 'all',
    'haze' (only the air catches it), 'things' (everything but the air) or 'her' (no lamp at all, only a pattern for
    light_her).
    zoom: >1 shrinks the pattern, slide(f)=(x,z) moves it (in R of the slide) - so that whole panes can glide over a
    face. ref: world point that gets the part (x,z) of the window."""

    def __init__(
        self,
        window: Window,
        src: Place,
        picture: str | list[str],
        power: float = 1.0,
        roll: Track = None,
        gain: Track = None,
        f0: int = 0,
        f1: int = 0,
        ext: float = 1.08,
        radius: float = 0.6,
        color: tuple[float, float, float] = (1, 1, 1),
        name: str = "PROJECTOR",
        cone: float | None = None,
        on: Catcher = "all",
        zoom: Track = None,
        slide: Callable[[int], tuple[float, float]] | None = None,
        ref: Vec | None = None,
        aim: Vec | None = None,
    ) -> None:
        self.window: Window = window
        self.ext: float = ext
        self.f0: int = f0
        self.pic: str | list[str] = picture
        c = window.loc
        shift = self._aim(slide, Vector(xyz(ref)), zoom, src) if ref is not None else slide
        fr = range(f0, f1 + 1)
        first = _then(src, f0)
        self.src: bpy.types.Object = empty(name + "_SRC", first)
        self.src["gain"] = 1.0
        self.src["roll"] = 0.0
        self.src["zoom"] = 1.0
        self.src["ox"] = 0.0
        self.src["oz"] = 0.0
        if callable(src):
            for f in fr:
                self.src.location = _then(src, f)
                _ = self.src.keyframe_insert("location", frame=f)
        self._play("gain", gain, fr)
        self._play("roll", roll, fr)
        self._play("zoom", zoom, fr)
        if shift:
            self._play("ox", lambda f: shift(f)[0], fr)
            self._play("oz", lambda f: shift(f)[1], fr)
        ls = bl.exact(bpy.data.lights.new(name, "SPOT"), bpy.types.SpotLight)
        d = (c - first).length
        ls.shadow_soft_size = radius
        ls.spot_blend = 0.0
        ls.spot_size = cone or min(3.0, 2 * math.atan(window.radius * ext * 1.45 / d))
        ls.energy = power * 4 * math.pi * math.pi * d * d
        ls.color = color
        o = bpy.data.objects.new(name, ls)
        scene().collection.objects.link(o)
        self.lamp: bpy.types.Object = o
        o.parent = self.src
        o.rotation_mode = "QUATERNION"
        if on == "haze":
            o.visible_diffuse = o.visible_glossy = o.visible_transmission = False
        if on == "things":
            o.visible_volume_scatter = False
        if on == "her":
            o.hide_render = True
        target = c if aim is None else Vector(xyz(aim))
        for f in fr if callable(src) else [f0]:
            o.rotation_quaternion = (target - _then(src, f)).to_track_quat("-Z", "Y")
            if callable(src):
                _ = o.keyframe_insert("rotation_quaternion", frame=f)
        ls.use_nodes = True
        nt = tree(ls)
        nt.nodes.clear()
        g = G(nt)
        out = nt.nodes.new("ShaderNodeOutputLight")
        ds = g.geo("Normal")
        col = self.at(g, direction=ds)  # Normal in a lamp shader = direction of the ray, world space
        e = g.emission(col, 1.0)
        _ = nt.links.new(e.s, out.inputs[0])

    def _play(self, k: str, track: Track, frames: range) -> None:
        """Write a value into the empty of the lamp, on every frame if it changes."""
        if callable(track):
            for f in frames:
                self.src[k] = float(track(f))
                _ = self.src.keyframe_insert(f'["{k}"]', frame=f)
        elif track is not None:
            self.src[k] = float(track)

    def _aim(
        self, slide: Callable[[int], tuple[float, float]] | None, ref: Vector, zoom: Track, src: Place
    ) -> Callable[[int], tuple[float, float]]:
        def fn(f: int) -> tuple[float, float]:
            s_ = _then(src, f)
            d = ref - s_
            c = self.window.loc
            t = (c.y - s_.y) / d.y
            z = zoom(f) if callable(zoom) else (zoom or 1.0)
            a, b = slide(f) if slide else (0, 0)
            return a - (s_.x + d.x * t - c.x) / self.window.radius * z, b - (
                s_.z + d.z * t - c.z
            ) / self.window.radius * z

        return fn

    def _drv(self, g: G, label: str, path: str) -> X:
        return followed(g, self.src, path, label)

    def picture(self, g: G, uv: X) -> X:
        path, moving = (self.pic, False) if isinstance(self.pic, str) else (self.pic[0], True)
        im = bpy.data.images.load(path, check_existing=not moving)
        _ = setup(im.colorspace_settings, name="sRGB")
        n = g.node("ShaderNodeTexImage", interpolation="Linear", extension="CLIP")
        if moving:
            im.source = "SEQUENCE"
        _ = setup(n, image=im)
        if moving:
            iu = bl.exact(n, bpy.types.ShaderNodeTexImage).image_user
            iu.frame_duration = len(self.pic)
            iu.frame_start = self.f0
            iu.frame_offset = int(os.path.basename(path).rsplit("_", 1)[1][:4]) - 1
            iu.use_auto_refresh = True
            iu.use_cyclic = False
        g.put(n.inputs[0], uv)
        return X(g, n.outputs[0])

    def at(self, g: G, point: X | None = None, direction: X | None = None, gained: bool = True) -> X:
        """colour of the light at a world point (or along a direction from the lamp)"""
        sx, sy, sz = (self._drv(g, "src" + k, f"location[{i}]") for i, k in enumerate("xyz"))
        c = self.window.loc
        s_ = g.xyz(sx, sy, sz)
        if point is not None:
            direction = point - s_
        if direction is None:
            raise ValueError("the light needs a point or a direction")
        d = direction
        t = (c.y - sy) / d.y
        px = (sx + d.x * t - c.x) * (1.0 / self.window.radius)
        pz = (sz + d.z * t - c.z) * (1.0 / self.window.radius)
        zo = self._drv(g, "zoom", '["zoom"]')
        px = px * zo + self._drv(g, "ox", '["ox"]')
        pz = pz * zo + self._drv(g, "oz", '["oz"]')
        ro = self._drv(g, "roll", '["roll"]')
        u, v = g.rot2(px, pz, ro)
        k = 0.5 / self.ext
        col = self.picture(g, g.xyz(u * k + 0.5, v * k + 0.5, 0.0))
        ok = g.m("GREATER_THAN", t, 0.0)
        return g.scale(col, ok * self._drv(g, "gain", '["gain"]')) if gained else g.scale(col, ok)

def light_her(
    beam: Projector | None,
    amb: float = 0.5,
    key: float = 1.0,
    frame: int | None = None,
    tint: tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> None:
    """Her drawing takes the coloured light of the Projector beam: lit parts = colour * (amb*tint + key * glass),
    shadow parts = colour * amb*tint (first call sets the tint). Aim toon.set_key along the same light first.
    Keyframe amb/key by calling again with frame=. Works on every copy of the toon shader (body, face, hair)."""
    o = toon.key_light()
    o["win_a"], o["win_k"] = float(amb), float(key)
    if frame is not None:
        for k in ("win_a", "win_k"):
            _ = o.keyframe_insert(f'["{k}"]', frame=frame)
    if beam is None:
        return
    for gr in list(bpy.data.node_groups):
        if not gr.name.startswith("OpusToon") or "WINLIGHT" in gr.nodes:
            continue
        g = G(gr)
        em = next(n for n in gr.nodes if n.type == "EMISSION")
        go = next(n for n in gr.nodes if n.type == "GROUP_OUTPUT")
        src = X(g, _fed(em.inputs[0]))
        lit = X(g, _fed(go.inputs["Lit"]))
        a, k = _prop(g, o, "win_a"), _prop(g, o, "win_k")
        c = g.vm("MULTIPLY", src, g.scale(beam.at(g, point=g.geo("Position")), lit * k) + g.scale(tint, a))
        _call(c, "WINLIGHT")
        _ = gr.links.new(c.s, em.inputs[0])

def _fed(socket: bpy.types.NodeSocket) -> bpy.types.NodeSocket:
    """Return the output that feeds an input of her shader."""
    if (out := bl.source(socket)) is None:
        raise ValueError(f"nothing is linked to {socket.name}")
    return out

def _call(x: X, name: str) -> None:
    """Name the node that makes a value, so that it is found again."""
    if x.s.node:
        x.s.node.name = name

def sweep_her(
    origin: Vec,
    direction: Vec,
    keys: Sequence[tuple[float, float]],
    soft: float = 0.10,
    bars: Sequence[tuple[Sequence[tuple[float, float]], float]] = (),
) -> None:
    """The light reaches her: a front travels through her along `direction` from `origin`. keys: [(frame, metres)].
    Before the front she stands in her shadow colours, behind it the toon light works as usual.
    bars=[(keys, half width)]: shadows of window bars behind the front, in the same measure (metres along
    `direction`): drawn like every other shadow on her, with a clean edge, upright when `direction` is level and
    square to the light."""
    o = toon.key_light()
    d = Vector(xyz(direction)).normalized()
    p = Vector(xyz(origin))
    for k, ks in [("win_s", keys)] + [(f"win_b{j}", b[0]) for j, b in enumerate(bars)]:
        for f, v in ks:
            o[k] = float(v)
            _ = o.keyframe_insert(f'["{k}"]', frame=f)
    for gr in list(bpy.data.node_groups):
        if not gr.name.startswith("OpusToon") or "SWEEP" in gr.nodes:
            continue
        g = G(gr)
        go = next(n for n in gr.nodes if n.type == "GROUP_OUTPUT")
        src = _fed(go.inputs["Lit"])
        links = [t for item in src.links or () if (t := item.to_socket)]
        ps = g.geo("Position")
        s_ = g.dot(ps - xyz(p), xyz(d))
        fr = _prop(g, o, "win_s")
        m = g.step(0.0, soft, fr - s_)
        for j, b in enumerate(bars):
            m = m * g.step(b[1] - 0.004, b[1] + 0.004, g.abs(s_ - _prop(g, o, f"win_b{j}")))
        if "GATE" in gr.nodes:
            _call(m, "SWEEP")
            _ = gr.links.new(m.s, gr.nodes["GATE"].inputs[1])
            continue
        n = X(g, src) * m
        _call(n, "SWEEP")
        for t in links:
            _ = gr.links.new(n.s, t)

def dust(
    beam: Projector | None,
    box0: tuple[float, float, float],
    box1: tuple[float, float, float],
    n: int = 4000,
    size: tuple[float, float] = (0.004, 0.016),
    gain: float = 1.0,
    ambient: float = 0.02,
    drift: tuple[float, float, float] = (0.02, -0.05, -0.03),
    swirl: float = 0.35,
    seed: int = 1,
    name: str = "DUST",
    burst: Callable[[G, X, X, X], X] | None = None,
    color: str = "#FFE9CC",
    px: float | None = None,
    pmax: float = 0.0011,
    lit: float = 0.0,
) -> bpy.types.Object:
    """Motes in the air that light up where the pattern of the Projector meets them (beam=None, lit=brightness: where
    any lamp really reaches them). box0/box1 corners in world space; drift m per second; swirl: size of the slow
    wandering (m).
    px / pmax: smallest and largest radius as a fraction of the distance to the camera, so far motes do not flicker
    and near ones never become discs (needs the camera to exist). burst(g,base,frame) may return an extra offset."""
    r = np.random.default_rng(seed)
    a, b = np.array(box0, float), np.array(box1, float)
    v = a + (b - a) * r.random((n, 3))
    sz = size[0] + (size[1] - size[0]) * r.random(n) ** 5
    me = mesh(name, v, [], recalc=False, attrs={"rs": sz, "rp": r.random((n, 3))})
    m, g, done = shader("M_" + name)
    w_ = g.geo("Position")
    c = lin(color)[:3]
    still = (c[0] * ambient, c[1] * ambient, c[2] * ambient)
    e = beam.at(g, point=w_) if beam else None
    tw = g.attr("tw", out=2)
    col = g.scale(g.vm("MULTIPLY", e, c), tw * gain) + still if e else g.xyz(*still)
    material_cycles(m).emission_sampling = "NONE"
    if lit:
        grey = tuple(x * lit for x in c)
        body = g.addsh(a=g.call("ShaderNodeBsdfDiffuse", {0: grey}), b=g.call("ShaderNodeBsdfTranslucent", {0: grey}))
        _ = done(g.addsh(body, g.emission(col, 1.0)))
    else:
        _ = done(g.addsh(g.transparent(), g.emission(col, 1.0)))
    _ = me.materials.append(m)
    _t, g, geo, fin = geonodes("GN_" + name)
    f = g.frame()
    tt = f * (1 / 24.0)
    p0 = g.pos()
    rp = g.named("rp", "FLOAT_VECTOR")
    q = p0 + g.vm("MULTIPLY", rp * (0.0) + (1.0, 1.0, 1.0), (0.0, 0.0, 0.0))
    d_ = b - a
    mv = g.scale(drift, tt) + g.scale(rp - (0.5, 0.5, 0.5), swirl * 0.6) * 0.0
    w = g.xyz(g.sin(tt * 0.55 + rp.x * 6.283), g.sin(tt * 0.43 + rp.y * 6.283), g.sin(tt * 0.62 + rp.z * 6.283))
    q = p0 + mv + g.scale(w, swirl)
    qx, qy, qz = ((x - float(lo)) % float(way) + float(lo) for x, lo, way in zip(g.sep(q), a, d_))
    q = g.xyz(qx, qy, qz)
    if burst:
        q = q + burst(g, p0, rp, f)
    rad = g.named("rs", "FLOAT")
    if px:
        ob = g.node("GeometryNodeObjectInfo", transform_space="ORIGINAL")
        put(ob.inputs[0], bl.eye())
        di = g.dist(q, X(g, ob.outputs["Location"]))
        rad = g.min(g.max(rad, di * px), di * pmax)
    tw = g.step(-0.2, 0.9, g.sin(tt * (1.3) + rp.x * 40.0 + rp.y * 17.0), (0.45, 1.0))
    mp = g.node("GeometryNodeMeshToPoints")
    _ = g.link(geo.s, mp.inputs["Mesh"])
    g.put(mp.inputs["Position"], q)
    g.put(mp.inputs["Radius"], rad)
    out = g.store(X(g, mp.outputs[0]), "tw", tw)
    out = g.store(out, "_shell", 1.0)
    out = g.setmat(out, m)
    o = obj(name, me)
    o.visible_shadow = False
    o.visible_diffuse = False
    _ = attach(o, fin(out))
    return o

class _Shaft(NamedTuple):
    """One bar of light: where it leaves the glass, half width, brightness, 0 for the strong one from the heart, share
    of the way to the ground that it goes, frames that it comes later."""

    at: F64
    half: float
    light: float
    warm: float
    cut: float
    late: float

# what the material of the bars reads at every point, in the order of the columns
_SHAFT_VALUES: Final[tuple[str, ...]] = ("su", "sv", "sl", "sg", "sr", "ss", "sw")

def shafts(
    window: Window,
    d: Vec,
    eye: tuple[float, float, float],
    n: int = 24,
    seed: int = 7,
    level: float = 1.0,
    start: float | None = None,
    color: str = "#FFEFD2",
    warm: str = "#FFC47A",
    hero: float = 1.0,
    size: float = 1.0,
    rim: tuple[float, float, float] = (0.02, 0.16, 0.03),
    ground: Callable[[float, float], float] | None = None,
    name: str = "SHAFTS",
) -> bpy.types.Object:
    """Sunlight that falls through the window as thin ivory bars: parallel, from high up, no two alike in width,
    brightness and length - never a wheel, never wedges, never to the edge of the frame.
    One of them is strong and upright: it leaves the lancet in the heart. Ribbons that face `eye` (a point on the way
    of the camera); brightness = way through a round beam. No volume, no noise, no cost.
    d: direction of the light ; start: frame on which they shoot out of the window (the heart first), None = always
    there ; rim: soft end at the sides, the bottom and the top of the picture.
    -> an empty, its ['g'] = brightness, can be keyed"""
    r = np.random.default_rng(seed)
    way = np.array(Vector(xyz(d)).normalized())
    es = empty(name)
    es["g"] = 1.0
    m = 30
    bars = [
        _Shaft(
            at=np.array(window.at(HERO)),
            half=window2d.HA * window.radius * 1.04,
            light=hero,
            warm=0.0,
            cut=1.0,
            late=0.0,
        )
    ]
    for k in range(n):
        a = 2 * math.pi * (k + 0.5) / n + r.normal(0, 0.02)
        q = r.uniform(0.42, 0.92) if math.cos(a) < 0.35 else r.uniform(0.36, 0.70)
        bars.append(
            _Shaft(
                at=np.array(window.loc)
                + np.array([math.sin(a) * q * window.radius, -0.2, math.cos(a) * q * window.radius]),
                half=size * (r.uniform(0.05, 0.13) if k % 4 else r.uniform(0.20, 0.36)),
                light=r.uniform(0.30, 1.0) ** 1.4
                * (1.0 if k % 4 else 0.42)
                * (1.0 - 0.72 * (math.sin(a) * q / 0.92) ** 2),
                warm=r.uniform(0, 1),
                cut=r.uniform(0.42, 1.0),
                late=1.5 + 3.5 * r.random() + q * 3,
            )
        )
    vs: list[F64] = []
    fs: list[Face] = []
    values: list[tuple[float, ...]] = []
    for bar in bars:
        t = np.arange(0, 70, 0.08)
        qs = bar.at[None] + way[None] * t[:, None]
        z = np.array([(ground or steps_ground)(float(x), float(y)) for x, y, _ in qs[::4]]).repeat(4)[: len(qs)]
        i = int(np.argmax(qs[:, 2] <= z)) or len(qs) - 1
        ln = float(t[i]) * bar.cut
        v = np.linspace(0, 1, m)
        c = bar.at[None] + way[None] * (v * ln)[:, None]
        s_ = np.cross(way, c - np.array(eye))
        s_ /= np.linalg.norm(s_, axis=1, keepdims=True) + 1e-9
        b = len(vs)
        for j in range(m):
            for u in (-1, 1):
                vs.append(c[j] + s_[j] * u * bar.half * (2.0 + 1.3 * v[j] if bar.warm else 1.12))
                values.append((u, v[j], ln, bar.light, bar.warm * 7.3 + bar.half * 31, bar.late, bar.warm))
        fs += [(b + 2 * j, b + 2 * j + 1, b + 2 * j + 3, b + 2 * j + 2) for j in range(m - 1)]
    me = mesh(name, vs, fs, recalc=False, attrs=dict(zip(_SHAFT_VALUES, np.array(values).T)))
    mt, g, done = shader("M_" + name)

    def at(k: str) -> X:
        return g.attr(k, out=2)

    u, v = at("su"), at("sv")
    f = g.frame()
    wi = g.tc("Window")
    big = g.step(0.0, 0.001, at("sw"))
    prof = g.mix(g.pow(g.clamp(1.0 - u * u), 0.95), g.exp(u * u * -5.0) * g.clamp(1.0 - u * u) * 1.25, big)
    body = g.step(0.0, 0.22, v) * (1.0 - g.step(0.45, 1.0, v) * g.mix(0.70, 0.92, big))
    smoke = g.noise(g.xyz(u * 0.55 + at("sr"), v * at("sl") * 0.16 - f * 0.010, at("sr") * 3.1), 1.0, 4, 0.62)
    strand = g.noise(g.xyz(u * 3.4 + at("sr") * 5.0, v * at("sl") * 0.035 - f * 0.004, at("sr") * 7.7), 1.0, 3, 0.55)
    # dust drifts through in clouds, the shaft itself is a bundle of threads
    smoke = (0.40 + 1.20 * g.step(0.28, 0.74, smoke)) * (0.62 + 0.80 * g.step(0.30, 0.70, strand))
    br = 0.80 + 0.20 * g.sin(f * 0.085 + at("sr") * 9.0)
    on = g.step(0.0, 0.35, (f - float(start) - at("ss")) * 0.24 - v) if start is not None else 1.0
    ed = g.step(0.0, rim[0] + 0.10, wi.x) * g.step(1.0, 1.0 - rim[0] - 0.10, wi.x) * g.step(rim[2], rim[1], wi.y)
    e = prof * body * smoke * br * on * ed * at("sg") * _prop(g, es, "g") * level
    material_cycles(mt).emission_sampling = "NONE"
    _ = done(g.addsh(g.transparent(), g.emission(g.mix(lin(color), lin(warm), at("sw") * 0.8), e)))
    _ = me.materials.append(mt)
    o = obj(name + "_M", me)
    o.visible_shadow = o.visible_diffuse = o.visible_glossy = False
    return es

# ------------------------------------------------------------------ steps, screen
def sanctuary(gold: bool = True, mat: bpy.types.Material | None = None) -> bpy.types.Object:
    """round steps that spread from the foot of the window like the rings of her first steps on the water; a line of
    gold in every edge, a line for every 15 degrees in the landing"""
    s = STEP
    st = mat or stone_mat("W_STEP")
    gd = bl.find(bpy.data.materials, "W_GOLD") or nave_mat.gilding("W_GOLD")
    e = empty("SANCTUARY", (WIN[0], WIN[1], 0))
    h_ = s.rise * (s.n + 1)
    prof: list[tuple[float, float]] = [(0.001, h_)]
    cvp = [0.0]
    edp = [0.0]
    ring_of = [0]
    g: list[Solid] = []
    ns = 192
    for k in range(s.n + 1):
        r = s.r0 + s.tread * k
        z = h_ - s.rise * k
        q = [(r - s.tread - 0.03 + 0.001, z, 0.9, 0.0), (r - s.tread + 0.10, z, 0.0, 0.0)] if k else []
        q += [
            (r - 0.30, z, 0.0, 0.0),
            (r - 0.035, z, 0.0, 0.55),
            (r - 0.010, z - 0.008, 0.0, 1.0),
            (r, z - 0.035, 0.0, 1.0),
            (r, z - 0.07, 0.0, 0.6),
            (r - 0.03, z - 0.085, 0.5, 0.0),
            (r - 0.03, z - s.rise + 0.03, 0.35, 0.0),
            (r - 0.03, z - s.rise, 0.9, 0.0),
        ]
        prof += [x[:2] for x in q]
        cvp += [x[2] for x in q]
        edp += [x[3] for x in q]
        ring_of += [k] * len(q)
        g.append(
            lathe(
                prof=[(r - 0.17, z - 0.004), (r - 0.17, z + 0.0035), (r - 0.135, z + 0.0035), (r - 0.135, z - 0.004)],
                seg=ns,
                axis="Z",
                a0=math.pi,
                a1=2 * math.pi,
            )
        )
    prof += [(s.foot - 0.03, -1.5), (0.001, -1.5)]
    cvp += [0.9, 0.9]
    edp += [0.0, 0.0]
    ring_of += [s.n] * 2
    v, f = lathe(prof, ns, axis="Z", a0=math.pi, a1=2 * math.pi)
    m = len(prof)
    own = np.array(ring_of)
    per = np.array([8 if k < 4 else 6 if k < 9 else 4 for k in range(s.n + 1)])[own]
    off = (np.array([(k * 5) % 8 for k in range(s.n + 1)])[own]) % per
    i = np.arange(ns)[:, None]
    c = (i + off[None]) % per[None]
    pr = np.array(prof)
    jd = np.minimum(c, per - c) * (math.pi / (ns - 1)) * np.maximum(pr[:, 0], 0.5)[None]
    rr = np.random.default_rng(8).random((s.n + 1, ns))
    bid = rr[own[None], ((i + off[None]) // per[None]) % ns][:-1]  # every ring is laid in blocks of its own
    me = mesh("STEPS", v, f, (st,), smooth=False, recalc=False)
    an = np.repeat(np.linspace(math.pi, 2 * math.pi, ns), m)
    us = np.stack(
        [
            an * np.tile(np.maximum(pr[:, 0], 1.0), ns),
            np.tile(np.r_[0, np.cumsum(np.hypot(*np.diff(pr, axis=0).T))], ns),
        ],
        1,
    )
    _ = aged(
        me=me,
        places=Places(
            jd=jd.ravel(), ed=np.tile(edp, ns), cv=np.tile(cvp, ns), hz=v[:, 2], dl=9.0, bid=bid.ravel(), uv=us
        ),
    )
    _ = obj("STEPS", me, parent=e)
    if gold:
        _ = obj("STEPLINES", aged(mesh("STEPLINES", *join(g), (gd,), smooth=False)), parent=e)
    if gold:
        rays = [
            Solid(
                verts=np.array(
                    [
                        [math.cos(a) * r + math.sin(a) * w * sx, math.sin(a) * r - math.cos(a) * w * sx, h_ + 0.003]
                        for r, w, sx in (
                            (3.0, 0.02, -1),
                            (3.0, 0.02, 1),
                            (s.r0 - 0.6, 0.05, 1),
                            (s.r0 - 0.6, 0.05, -1),
                        )
                    ]
                ),
                faces=[(0, 1, 2, 3)],
            )
            for a in np.linspace(math.pi, 2 * math.pi, 13).tolist()
        ]
        _ = obj("RAYS", aged(mesh("RAYS", *join(rays), (gd,), smooth=False)), parent=e)
    return e

def screen(x1: float = 23.0, pitch: float = 1.45, top: float = 62.0) -> tuple[bpy.types.Object, bpy.types.Object]:
    """the rose hangs in a screen of slender upright strokes, black with a line of gold"""
    black = bl.find(bpy.data.materials, "W_LEAD") or nave_mat.lead("W_LEAD")
    gd = bl.find(bpy.data.materials, "W_GOLD") or nave_mat.gilding("W_GOLD")
    ps: list[Solid] = []
    gds: list[Solid] = []
    r_ = WIN_R * 1.075
    z0 = STEP.rise * (STEP.n + 1)
    n = int(x1 / pitch)

    def bar_(x: float, a: float, b: float) -> None:
        h = 0.075
        d = 0.12
        corners = ((1, 1), (-1, 1), (-1, -1), (1, -1))
        ps.append(
            Solid(
                verts=np.array([[x + sx * h, sy * d, z] for z in (a, b) for sx, sy in corners]),
                faces=[(0, 1, 2, 3), (7, 6, 5, 4), *((i, (i + 1) % 4, 4 + (i + 1) % 4, 4 + i) for i in range(4))],
            )
        )
        gds.append(Solid(np.array([[x + sx * 0.020, -d - 0.012, z] for z in (a, b) for sx in (-1, 1)]), [(0, 1, 3, 2)]))

    for i in range(-n, n + 1):
        x = (i + 0.5) * pitch
        if abs(x) < r_:
            q = math.sqrt(r_ * r_ - x * x)
            bar_(x, z0, WIN[2] - q)
            bar_(x, WIN[2] + q, top)
        else:
            bar_(x, z0, top)
    a = obj("SCREEN", mesh("SCREEN", *join(ps), (black,), smooth=False), loc=(WIN[0], WIN[1] + 0.35, 0))
    b = obj("SCREENG", mesh("SCREENG", *join(gds), (gd,), smooth=False), loc=(WIN[0], WIN[1] + 0.35, 0))
    a.visible_shadow = b.visible_shadow = False
    return a, b

# ------------------------------------------------------------------ the hall round it
def hall(
    sea: bool = True, banners: bool = True, lances: bool = True, swell: float = 0.10
) -> cathedral.Cathedral | None:
    """the finished cathedral (without its own rose, sun and floor lights) -> handle; a plain stand-in nave
    (--standin) -> None"""
    if "--standin" not in sys.argv:
        c = cathedral.cathedral(built=1.0, rose=False, sun=False, sea=sea, banners=banners, lances=lances)
        if sea:
            c.sea["swell"] = swell  # the sea has gone out of the house: wet stone and puddles, hardly a ripple
        return c
    if sea:
        _ = ocean(6000, strength=0.08, rough=0.03)
    stone = stone_mat("H_STONE")
    gold = pbr("H_GOLD", "gold", 0.28, 1.0, bump=0.05, bump_scale=6)
    col = column_mesh(h=44, r=1.55)
    _ = col.materials.append(stone)
    w_, bay, nb, h = 26, 15, 13, 44
    rib_c = rib_mesh("ribx", (-w_ / 2, 0, h), (w_ / 2, 0, h), 17, r=0.62)
    _ = rib_c.materials.append(stone)
    d1 = rib_mesh("ribd", (-w_ / 2, 0, h), (w_ / 2, bay, h), 17.5, r=0.36)
    d2 = rib_mesh("ribd2", (w_ / 2, 0, h), (-w_ / 2, bay, h), 17.5, r=0.36)
    for m in (d1, d2):
        _ = m.materials.append(gold)
    side = arch_plane("sidearch", bay, 10, 0.9, 1.3, 16)
    _ = side.materials.append(stone)
    for k in range(nb):
        y = 26 + k * bay
        for sx in (-1, 1):
            _ = obj("col", col, loc=(sx * w_ / 2, y, -1.0))
            _ = obj("col2", col, loc=(sx * (w_ / 2 + 15), y, -1.0), scale=(0.8, 0.8, 0.72))
            if k < nb - 1:
                _ = obj("sa", side, loc=(sx * w_ / 2, y, h - 1), rot=(0, 0, math.pi / 2))
        _ = obj("rib", rib_c, loc=(0, y, -1))
        if k < nb - 1:
            _ = obj("d1", d1, loc=(0, y, -1))
            _ = obj("d2", d2, loc=(0, y, -1))
    if banners:
        cb = cloth_mat("bk", "#17100E", "gold", "orange")
        co = cloth_mat("bo", "#C2451A", "gold", "ivory")
        for k in range(nb - 1):
            for sx in (-1, 1):
                b = banner("ban", 4.6, 19, cb if (k + (sx > 0)) % 2 else co)
                b.location = (sx * (w_ / 2 - 2.3), 26 + k * bay + bay / 2, h - 7)
                wind(b, 0.5, 8, phase=k + sx * 0.5)
    return None

# ------------------------------------------------------------------ light from outside
class Gap(NamedTuple):
    """A hole in the clouds: a point on the axis of the shaft of light that falls through it, its size in metres
    (width: level, length: across it), its brightness."""

    x: float
    y: float
    z: float
    width: float
    length: float
    strength: float

@dataclass(slots=True, frozen=True)
class Night:
    """Direction of the moonlight and the places where the clouds let it through."""

    d: tuple[float, float, float]
    shafts: list[Gap]

class CloudSheet(NamedTuple):
    """The sheet of cloud as a picture: its corner and size in metres, first and last frame."""

    image: bpy.types.Image
    corner: F64
    size: tuple[float, float]
    f0: int
    f1: int

# where the clouds are torn over the sanctuary and the nave: far mist behind the glass, the two sides, one on each
# pier of the right row; the last five stand in the nave (S16 looks back at them). The same night in S15, S16, S20 and
# S21
NIGHT: Final[Night] = Night(
    d=(-0.44, 0.20, -0.87),
    shafts=[
        Gap(-46, 268, 8, 5, 9, 0.9),
        Gap(-20, 276, 8, 3, 7, 0.8),
        Gap(4, 280, 8, 5, 9, 0.8),
        Gap(34, 262, 8, 4, 9, 0.9),
        Gap(66, 270, 8, 9, 14, 0.6),
        Gap(17.4, 200, 8, 1.3, 2.6, 1.0),
        Gap(21, 204, 8, 0.8, 2.2, 0.7),
        Gap(27, 214, 8, 2.6, 5, 0.7),
        Gap(-24, 214, 3, 2.0, 4, 0.8),
        Gap(12.4, 189.6, 5, 2.3, 4.5, 1.0),
        Gap(12.2, 204.6, 9, 1.7, 3.4, 1.0),
        Gap(3, 172, 2, 3.0, 6, 0.8),
        Gap(17, 166, 3, 2.6, 6, 0.7),
        Gap(-7, 150, 2, 3.5, 8, 0.7),
        Gap(9, 132, 2, 3.5, 8, 0.6),
        Gap(24, 140, 2, 4.0, 9, 0.5),
    ],
)

def cloud(e1: Vector, e2: Vector, shafts: Sequence[Gap], strands: float, px: float = 0.16) -> CloudSheet:
    """the torn sheet of cloud of moonlight() as a picture, three moments of the shot in R, G, B. Its light is a metre
    soft by the time it arrives, so 16 cm are fine enough, and a shadow ray reads one picture instead of two noises
    and a hundred and fifty sums (they would take half the time of a frame)"""
    sc = scene()
    f0, f1 = sc.frame_start, sc.frame_end
    a = np.array([(e1.dot(Vector(q[:3])), e2.dot(Vector(q[:3])), *q[3:]) for q in shafts], float)
    lo: F64 = (a[:, :2] - a[:, 2:4] / 2).min(0) - 4
    nx, ny = (int(q) for q in np.ceil(((a[:, :2] + a[:, 2:4] / 2).max(0) + 4 - lo) / px))
    p = (
        ROOT
        + "/blender/shots/_cache/cathedral/moon_"
        + hashlib.md5(repr((a.round(3).tolist(), strands, px, f0, f1, 3)).encode()).hexdigest()[:8]
        + ".npy"
    )
    if os.path.exists(p):
        sheet: Floats = np.load(p)
    else:
        u, v = np.meshgrid(float(lo[0]) + (np.arange(nx) + 0.5) * px, float(lo[1]) + (np.arange(ny) + 0.5) * px)
        sheet = np.ones((ny, nx, 4), "f2")

        def st(a_: float, b_: float, x: F64) -> F64:
            return nave_geo.sm(0, 1, (x - a_) / (b_ - a_))

        def nz(s_: float, o: int, seed: int, z: float) -> F64:
            at = np.stack([u * s_, v * 0.30 * s_, np.full_like(u, z * s_)], -1, dtype=float)
            n = nave_geo.fnoise(at, seed, o, 0.6)
            return (n - n.mean()) / n.std()

        for c, f in enumerate((f0, (f0 + f1) / 2, f1)):
            n1 = nz(0.55, 4, 3, f * 0.0045) * 0.070
            n2 = nz(2.9, 2, 9, f * 0.0045) * 0.072
            sheet[..., c] = sum(
                st(w * 0.5 + 0.35, w * 0.5 - 0.55, np.abs(u - x) + n1 * 0.8)
                * st(h * 0.5 + 1.2, h * 0.5 - 1.4, np.abs(v - y) + n1 * 1.6)
                * s_
                for x, y, w, h, s_ in a
            ) * ((1 - strands) + strands * nave_geo.sm(0.34, 0.64, 0.5 + n1 * 0.62 + n2 * 0.38) * 1.25)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        t = f"{p}.{os.getpid()}.npy"
        np.save(t, sheet)
        os.replace(t, p)
    im = bpy.data.images.new("MOON_CLOUD", nx, ny, alpha=True, float_buffer=True, is_data=True)
    im.alpha_mode = "CHANNEL_PACKED"
    bl.paint(im, sheet.astype("f4").ravel())
    im.update()
    im.pack()
    return CloudSheet(im, lo, (nx * px, ny * px), f0, f1)

def _only_air(o: bpy.types.Object) -> None:
    """Hide a light from everything that has a surface."""
    o.visible_diffuse = o.visible_glossy = o.visible_transmission = False

def moonlight(
    d: tuple[float, float, float] = (-0.33, -0.28, -0.90),
    key: float = 4.0,
    air: float = 60.0,
    color: str = "#DDE4EC",
    soft: float = 0.0032,
    shafts: Sequence[Gap] = (),
    leak: float = 0.07,
    strands: float = 0.75,
    top: float = 300.0,
    centre: tuple[float, float] = (0, 190),
    name: str = "MOON",
) -> list[bpy.types.Object]:
    """Cold light from high up. The house has no walls, so what lets the light in is a sheet of cloud far above it
    with a few tall gaps: shafts=[(x,y,z, width, length, strength)] = a point on the axis of each shaft and its size
    in metres (width: level, length: across it). Everything else gets only `leak`. The gaps are torn (strands) and
    drift a little, so a shaft is made of threads. One lamp for things, one that only the air sees (graded apart).
    The sheet hangs above every other lamp (projectors stand up to 260 m high), so it shades only this light. ->
    things lamp, air lamp, cloud"""
    way = Vector(d).normalized()
    out: list[bpy.types.Object] = []
    for part, p in (("KEY", key), ("AIR", air)):
        ls = sun((0, 0, 0), p, color, soft)
        ls.name = name + "_" + part
        ls.rotation_mode = "QUATERNION"
        ls.rotation_quaternion = way.to_track_quat("-Z", "Y")
        out.append(ls)
    out[0].visible_volume_scatter = False
    _only_air(out[1])
    e1 = bl.cross(way, Vector((0, 0, 1))).normalized()
    e2 = bl.cross(way, e1).normalized()
    m, g, done = shader("M_" + name + "_CLOUD")
    ps = g.geo("Position")
    im, lo, sz, f0, f1 = cloud(e1, e2, shafts, strands)
    n = g.node("ShaderNodeTexImage", image=im, interpolation="Linear", extension="CLIP")
    g.put(
        sock=n.inputs[0],
        v=g.xyz(
            x=(g.dot(ps, xyz(e1)) - float(lo[0])) * (1.0 / sz[0]),
            y=(g.dot(ps, xyz(e2)) - float(lo[1])) * (1.0 / sz[1]),
            z=0.0,
        ),
    )
    r_, g_, b_ = g.sep(g.call("ShaderNodeVectorMath", {0: X(g, n.outputs[0])}, operation="ADD"))
    t = (g.frame() - float(f0)) * (2.0 / max(1, f1 - f0))
    k = g.mix(g.mix(r_, g_, g.clamp(t)), b_, g.clamp(t - 1.0)) + leak
    material_cycles(m).emission_sampling = "NONE"
    _ = done(g.transparent(g.xyz(k, k, k)))
    o = obj(
        name=name + "_CLOUD",
        me=box_mesh(name + "_CLOUD", (5000, 5000, 0.01), m),
        loc=(centre[0] - way.x / way.z * -top, centre[1] - way.y / way.z * -top, top),
    )
    _only_air(o)
    o.visible_camera = o.visible_volume_scatter = False
    out.append(o)
    return out

# ------------------------------------------------------------------ the window as a source of light
# in a cold night (S15, S16)
def own_light(
    window: Window,
    rings: tuple[float, float, float, float, float] = (2.05, 1.85, 1.60, 1.34, 1.10),
    heart: float = 1.70,
    dead: float = 0.60,
) -> None:
    """The glass gives light of its own: most round the heart, less towards the tips. rings: brightness of the five
    panes of a petal from the centre outwards; heart: the seven living panes in the middle; dead: the lancet that has
    not passed"""
    for i, o in enumerate(window.panes):
        amber, red, flash, _gain = o.color
        gain = rings[i % window2d.RINGS] if i < window2d.PETALS else heart if i != HERO else dead
        window.state[i] = Glow(amber, red, flash, gain)
        o.color = window.state[i]
    me = bl.mesh(window.panes[HERO])
    gl = window.glass
    see, gl.see = gl.see, 0.0
    me.materials[1] = gl.make_back()
    gl.see = see
    # nothing shines through it from behind, and its lower edge does not mirror the steps
    me.materials[2] = window.black

def _hang(owner: Struct, path: str, beam: Projector, times: float | None = None) -> None:
    """Tie a value to the brightness of a slide."""
    follow(owner, path, beam.src, '["gain"]', "g", times)

def rose_light(
    window: Window,
    beam: Projector,
    floor: tuple[str, float] | None = None,
    power: float = 620.0,
    aura: float = 0.44,
    air: float = 1.5,
    bars: float = 0.12,
    color: str = "#FFC88C",
) -> tuple[bpy.types.Object, bpy.types.Object]:
    """what a window of that size and brightness does to a dark hall: a broad soft light from the whole rose on steps,
    floor and the piers beside it; a trace of its colours in the haze in front of it; and an aura: the mist behind the
    screen is lit up,
    so that the black strokes stand before it and the ring has an edge. And a few pale bars of light fall from the
    petals to the steps, but none from the middle. floor=(slide, power): the coloured pattern on the stones, when beam
    itself is only for her drawing. All of it hangs on that slide: where its gain dies (S16 takes the window apart),
    they die with it. The names begin with MOON: S16 leaves such things out of its drawing"""

    ls = area(
        loc=(window.loc.x, window.loc.y - 1.1, window.loc.z),
        look=(window.loc.x, window.loc.y - 26, 0),
        size=window.radius * 1.7,
        power=power,
        color=color,
    )
    ls.name = "MOON_ROSE"
    _hang(lamp(ls), "energy", beam, power)
    ls.visible_camera = ls.visible_glossy = ls.visible_transmission = ls.visible_volume_scatter = False
    slides: list[tuple[str | list[str], float, Catcher]] = [(beam.pic, air, "haze")]
    if floor:
        slides.append((*floor, "things"))
    tone = lamp(beam.lamp).color
    for pic, p_, on in slides:
        q = Projector(
            window=window,
            src=beam.src.location.copy(),
            picture=pic,
            power=p_,
            color=(tone.r, tone.g, tone.b),
            on=on,
            name="MOON_" + on.upper(),
        )
        _hang(q.src, '["gain"]', beam)
    m, g, done = shader("M_MOON_AURA")
    p = g.tc("Object")
    r = g.len(g.xyz(p.x, p.z, 0.0))
    w = g.noise(g.xyz(p.x * 1.3, p.z * 1.3, g.frame() * 0.0035), 1.0, 3, 0.55)
    lv = g.val(aura)
    _hang(lv.s, "default_value", beam, aura)  # soft, a little uneven, drifting so slowly that nobody sees it move
    e = (
        (g.exp(r * r * -1.25) * 0.80 + g.exp(r * -1.75) * 0.36)
        * (0.66 + 0.68 * w)
        * g.step(3.1, 1.7, r)
        * g.step(0.70, 1.12, r, (0.20, 1.0))
    )
    material_cycles(m).emission_sampling = "NONE"
    _ = done(
        g.addsh(
            a=g.transparent(),
            b=g.emission(g.mix((1.0, 0.66, 0.35, 1), (1.0, 0.56, 0.32, 1), g.step(0.3, 1.7, r)), e * lv),
        )
    )
    me = bpy.data.meshes.new("MOON_AURA")
    s = 3.2
    me.from_pydata([(-s, 0, -s), (s, 0, -s), (s, 0, s), (-s, 0, s)], [], [(0, 1, 2, 3)])
    _ = me.materials.append(m)
    o = obj("MOON_AURA", me, loc=(window.loc.x, window.loc.y + 0.75, window.loc.z))
    o.scale = (window.radius,) * 3
    o.visible_shadow = o.visible_diffuse = o.visible_volume_scatter = False
    if bars:
        es = shafts(
            window=window,
            d=(window.loc - beam.src.location).normalized(),
            eye=(0, 184, 3.2),
            level=bars,
            hero=0.0,
            color="#FFF1DC",
            warm="#FFD9A6",
            name="MOON_BARS",
        )
        _hang(es, '["g"]', beam)
    if b := bl.find(bpy.data.objects, "MOON_BARS_M"):
        bm = bmesh.new()
        bm.from_mesh(bl.mesh(b))
        _ = bmesh.ops.delete(bm, geom=[v for v in bm.verts if abs(v.co.x - window.loc.x) < 2.7], context="VERTS")
        bm.to_mesh(bl.mesh(b))
        bm.free()  # the middle stays empty, and nothing comes near her
    for q in (o, b):  # her drawing looks for shadows with rays of its own: light is not in the way of light
        if q:
            a = bl.layer(bl.mesh(q), "_shell", "FLOAT", "POINT")
            a.data.foreach_set("value", np.ones(len(bl.mesh(q).vertices), "f4"))
    return ls, o

def shaft_lamp(
    src: Vec,
    to: Vec,
    radius: float = 2.5,
    key: float = 6.0,
    air: float = 120.0,
    color: str = "#DDE4EC",
    blend: float = 0.45,
    name: str = "SHAFT",
) -> list[bpy.types.Object]:
    """one more shaft for a single picture: from `src` through `to`, `radius` metres wide there. key = light on the
    stone, air = light in the haze (both as irradiance at `to`) -> [lamps]"""
    a, b = Vector(xyz(src)), Vector(xyz(to))
    d = (b - a).length
    out: list[bpy.types.Object] = []
    for n, e in (("KEY", key), ("AIR", air)):
        ls = spot(a, b, e * 4 * math.pi * d * d, 2 * math.atan(radius / d), blend, color, 0.12)
        ls.name = name + "_" + n
        out.append(ls)
    out[0].visible_volume_scatter = False
    _only_air(out[1])
    return out

# ------------------------------------------------------------------ haze
def haze(
    size: tuple[float, float, float],
    loc: tuple[float, float, float],
    far: float = 200.0,
    color: str = "#CFC6B8",
    level: float = 0.18,
    scatter: float = 0.0,
    aniso: float = 0.5,
    tint: str = "#FFF1DC",
    top: float | None = None,
    noise: float = 0.0,
    scale: float = 0.02,
    drift: float = 0.004,
    fill: float = 1.0,
) -> bpy.types.Object:
    """Air you can see. far: distance at which a thing has lost 63 % of itself; color*level: what it turns into. This
    part is pure emission and absorption, so it has no noise.
    scatter: extra density that catches real light (beams of the Projector). top: height at which the air is clear
    (falls off smoothly from the floor).
    fill: how much brighter the air is for the stones than for the camera: the light of the night sky (soft modelling
    without more fog in the picture; from above there is more of it, because there the way through the air is longer).
    Nothing in here may ask for a place or a direction unless top or noise do: air that is the same everywhere is
    solved in one step, everything else is marched and costs three times the frame."""
    _ = bpy.ops.mesh.primitive_cube_add(size=1, location=loc)
    f = picked()
    f.scale = size
    f.name = "HAZE"
    f.display_type = "WIRE"
    f.visible_shadow = False
    m = bpy.data.materials.new("W_HAZE")
    m.use_nodes = True
    nt = tree(m)
    nt.nodes.clear()
    o = nt.nodes.new("ShaderNodeOutputMaterial")
    g = G(nt)
    p = g.geo("Position")
    k: Num = 1.0
    if top is not None:
        k = g.step(loc[2] - size[2] / 2, top, p.z, (1.0, 0.12))
    if noise:
        cloudy = g.noise(p * (1.0, 1.0, 1.7), scale, 4, 0.55, w=g.frame() * drift)
        k = k * g.step(0.28, 0.74, cloudy, (1.0 - noise, 1.0 + noise))
    c = lin(color)
    s0 = 1.0 / far
    ab = g.node("ShaderNodeVolumeAbsorption")
    put(ab.inputs["Color"], (0, 0, 0, 1))
    g.put(ab.inputs["Density"], k * s0 if isinstance(k, X) else s0)
    em = g.node("ShaderNodeEmission")
    put(em.inputs[0], c)
    lv = k * (s0 * level)
    lv = lv if fill == 1.0 else lv * g.mix(1.0, fill * 0.55, g.path("Is Diffuse Ray"))
    g.put(em.inputs[1], lv)
    sh = g.addsh(X(g, ab.outputs[0]), X(g, em.outputs[0]))
    if scatter:
        sc = g.node("ShaderNodeVolumeScatter")
        put(sc.inputs["Color"], lin(tint))
        put(sc.inputs["Anisotropy"], aniso)
        g.put(sc.inputs["Density"], k * scatter if isinstance(k, X) else scatter)
        sh = g.addsh(sh, X(g, sc.outputs[0]))
    _ = nt.links.new(sh.s, o.inputs["Volume"])
    _ = bl.mesh(f).materials.append(m)
    return f

def sky(top: str = "#2A2A2C", low: str = "#B9B0A2", level: float = 0.30, power: float = 2.2) -> bpy.types.Node:
    """what is seen outside between the columns: a pale band over the horizon that dies away upwards"""
    nt = tree(bl.world())
    nt.nodes.clear()
    o = nt.nodes.new("ShaderNodeOutputWorld")
    g = G(nt)
    d = g.geo("Incoming")
    z = g.clamp(g.abs(d.z))
    c = g.mix(lin(low), lin(top), g.pow(z, 1.0 / power))
    b = g.node("ShaderNodeBackground")
    g.put(b.inputs[0], c)
    put(b.inputs[1], level)
    _ = nt.links.new(b.outputs[0], o.inputs[0])
    return b

# ------------------------------------------------------------------ her place on the steps
def steps_height(xs: F64) -> F64:
    """height of the steps for an array of points (floor for dyn.bake)"""
    r = np.hypot(xs[..., 0] - WIN[0], xs[..., 1] - WIN[1])
    k = np.ceil((r - STEP.r0) / STEP.tread - 1e-6)
    h = STEP.rise * (STEP.n + 1 - np.maximum(0, k))
    return np.where(r < STEP.foot, np.maximum(h, 0.0), 0.0)

def steps_ground(x: float, y: float) -> float:
    return float(steps_height(np.array([[x, y, 0.0]]))[0])

def seated(
    actor: Actor,
    start: float = -1e9,
    end: float = -1e9,
    xy: tuple[float, float] | None = None,
    yaw: float = 180.0,
    head: tuple[float, float, float] = (-16, 3, -6),
) -> Actor:
    """She sits on the step with folded legs, hands in her lap, facing the window. actor = anim.Actor. Blend it in over
    [start,end]; leaving it is up to the next move."""
    from char.lib import anim

    x, y = xy or (SEAT[0], SEAT[1])
    z = steps_ground(x, y)
    q = anim.rot(0, 0, yaw)
    _ = actor.pose(
        start=start,
        end=end,
        up=-0.765,
        fwd=0.0,
        hips=(-4, 0, 0),
        spine=(7, 1, 2),
        chest=(5, -1, 3),
        neck=(head[0] * 0.45, head[1] * 0.4, head[2] * 0.4),
        head=(head[0] * 0.55, head[1] * 0.6, head[2] * 0.6),
        lag=0,
    )
    for sd, m in (("L", 1), ("R", -1)):
        p = Vector((x, y, z)) + q @ Vector((m * 0.095 + 0.02, 0.235, 0))
        p.z = z
        actor.plants[sd][:] = [
            anim.Plant(
                t=start, pos=p, yaw=yaw + m * -14, lift=None, h=0.05, pitch=152.0, carry=False, land=152.0, flat=3.2
            )
        ]

    def lap(sd: str) -> Reaching:
        return actor.target(
            at=(-0.225, 0.30, -0.905) if sd == "R" else (-0.235, 0.335, -0.90),
            elbow=(0.75, -0.55, -0.25),
            fingers=(-0.62, 0.70, -0.30),
            palm=(-0.05, -0.45, -0.90) if sd == "R" else (-0.1, 0.35, 0.93),
            space="body",
        )

    for sd in "LR":
        _ = actor.arm(sd, lap(sd), start, end, lag=0)
    _ = actor.hand("LR", "relaxed", start, end)
    return actor

def spread(
    until: float,
    strength: float = 30.0,
    lift: float = 8.0,
    centre: Vec | None = None,
    then: Callable[[float, F64], F64] | None = None,
) -> Callable[[float, F64], F64]:
    """wind for dyn.bake: lays the skirt out in a circle round the seat while the simulation warms up, then dies
    (frame `until`), afterwards `then`"""
    c = np.array(SEAT if centre is None else centre, float)

    def w(t: float, xs: F64) -> F64:
        k = min(max((until - t * 24.0) / 14.0, 0.0), 1.0)
        o = np.zeros_like(xs)
        if k > 0:
            d = xs - c
            h = d * np.array([1, 1, 0])
            r = np.linalg.norm(h, axis=1, keepdims=True) + 1e-6
            low = np.clip((0.75 - d[:, 2:3]) / 0.5, 0, 1)
            o += (
                k
                * low
                * (
                    h / r * strength * np.clip((0.95 - r) / 0.4, -0.3, 1)
                    + np.array([0, 0, 1.0]) * lift * np.clip((0.45 - r) / 0.3, 0, 1)
                )
            )
        if then is not None:
            o = o + then(t, xs) * (1 - k)
        return o

    return w

def puffs(
    window: Window,
    events: Sequence[tuple[int | Vec, float, float]],
    n: int = 150,
    size: tuple[float, float] = (0.005, 0.030),
    speed: float = 2.8,
    life: int = 24,
    color: str = "#FFD28A",
    gain: float = 1.0,
    g: float = 1.5,
    seed: int = 3,
    shards: bool = True,
    name: str = "PUFFS",
) -> bpy.types.Object:
    """glass dust and gold flakes jump from the edge of a pane when it locks. events: [(pane or world point, frame,
    strength)]"""
    r = np.random.default_rng(seed)
    vs: list[F64] = []
    speeds: list[F64] = []
    births: list[F64] = []
    sizes: list[F64] = []
    lives: list[F64] = []
    seeds: list[F64] = []
    for i, f, k in events:
        m = int(n * k)
        if isinstance(i, int):
            co = np.array([v.co for v in bl.mesh(window.panes[i]).vertices])
            c = len(co) // 6
            ring = co[c : 2 * c]
            j = r.integers(0, c, m)
            p = ring[j] * (1 + 0.01 * r.random((m, 1)))
            out = p * np.array([1, 0, 1])
            out /= np.linalg.norm(out, axis=1, keepdims=True) + 1e-9
            q = np.array(Euler((0, window2d.angle(i), 0)).to_matrix())
            s_ = speed * (0.15 + r.random(m) ** 2.2)[:, None]
            v = (
                (
                    out * (0.55 + 0.5 * r.random((m, 1)))
                    + np.array([0, -1, 0]) * (0.25 + 0.9 * r.random((m, 1)))
                    + 0.45 * r.normal(size=(m, 3))
                )
                * s_
                * (0.6 + 0.4 * k)
            )
            vs.append(p @ q.T + np.array(window.at(i)) + np.array([0, -0.06, 0]))
            speeds.append(v @ q.T)
            births.append(np.full(m, float(f)))
        else:  # a point in space: sparks in all directions, a little upwards
            v = r.normal(size=(m, 3))
            v /= np.linalg.norm(v, axis=1, keepdims=True) + 1e-9
            v = v * (speed * (0.12 + r.random(m) ** 2.4)[:, None]) + np.array([0, 0, speed * 0.12])
            vs.append(np.array(i) + v * 0.002)
            speeds.append(v)
            births.append(float(f) + r.random(m) * 0.9 - 0.45)
        sizes.append(size[0] + (size[1] - size[0]) * r.random(m) ** 4)
        lives.append(life * (0.35 + 0.65 * r.random(m)))
        seeds.append(r.random((m, 3)))
    attrs = {"v0": speeds, "t0": births, "rs": sizes, "lf": lives, "rp": seeds}
    me = mesh(name, np.concatenate(vs), [], recalc=False, attrs={k: np.concatenate(v) for k, v in attrs.items()})
    m, gg, done = shader("M_" + name)
    c = lin(color)
    tw = gg.attr("tw", out=2)
    fa = gg.step(-0.3, 1.0, gg.dot(gg.geo("True Normal"), (-0.42, -0.62, 0.66)), (0.30, 1.9)) if shards else 1.0
    e = gg.scale((c[0], c[1], c[2]), tw * gain * fa)
    material_cycles(m).emission_sampling = "NONE"
    _ = done(gg.emission(e, 1.0))
    _ = me.materials.append(m)
    _t, q, geo, fin = geonodes("GN_" + name)
    f = q.frame()
    ag = f - q.named("t0")
    u = ag / q.named("lf")
    tt = q.max(ag, 0.0) * (1 / 24.0)
    dr = 3.2
    p = (
        q.pos()
        + q.scale(q.named("v0", "FLOAT_VECTOR"), (1.0 - q.exp(tt * -dr)) * (1 / dr))
        + q.xyz(0.0, 0.0, tt * tt * (-0.5 * g))
    )
    on = (ag > -0.01) * (u < 1.0)
    rp = q.named("rp", "FLOAT_VECTOR")
    rad = q.named("rs") * q.sqrt(q.clamp(1.0 - u)) * on
    tw = (
        q.step(-0.4, 1.0, q.sin(ag * 1.9 + rp.x * 40.0), (0.25, 1.0))
        * q.clamp(1.3 - u)
        * (1.0 + 3.0 * q.exp(ag * -0.55))
    )
    if shards:  # splinters and gold leaf: thin crooked triangles that tumble
        sm = mesh(
            name=name + "_shard",
            vs=[(-1.0, -0.35, 0.0), (1.25, -0.10, 0.12), (-0.15, 0.75, -0.10), (0.10, 0.05, 0.22)],
            fs=[(0, 1, 3), (1, 2, 3), (2, 0, 3), (0, 2, 1)],
            mats=(m,),
        )
        so = obj(name + "_shard", sm, loc=(0, 0, -500))
        so.hide_render = True
        oi = q.node("GeometryNodeObjectInfo", transform_space="ORIGINAL")
        put(oi.inputs[0], so)
        mp = q.node("GeometryNodeMeshToPoints")
        _ = q.link(geo.s, mp.inputs["Mesh"])
        q.put(mp.inputs["Selection"], on)
        q.put(mp.inputs["Position"], p)
        st = q.store(X(q, mp.outputs[0]), "tw", tw)
        ip = q.node("GeometryNodeInstanceOnPoints")
        _ = q.link(st.s, ip.inputs["Points"])
        _ = q.link(oi.outputs["Geometry"], ip.inputs["Instance"])
        q.put(ip.inputs["Rotation"], q.scale(rp, 6.283) + q.scale(rp - (0.5, 0.5, 0.5), q.max(ag, 0.0) * 0.9))
        k_ = rad * 1.55
        q.put(ip.inputs["Scale"], q.xyz(k_ * (1.0 + rp.x * 1.3), k_ * (0.45 + rp.y * 0.6), k_))
        out = q.call("GeometryNodeRealizeInstances", {0: X(q, ip.outputs[0])})
    else:
        mp = q.node("GeometryNodeMeshToPoints")
        _ = q.link(geo.s, mp.inputs["Mesh"])
        q.put(mp.inputs["Selection"], on)
        q.put(mp.inputs["Position"], p)
        q.put(mp.inputs["Radius"], rad)
        out = q.store(X(q, mp.outputs[0]), "tw", tw)
    out = q.setmat(out, m)
    o = obj(name, me)
    o.visible_shadow = False
    _ = attach(o, fin(out))
    return o

def paper(
    y: float = 1.15,
    size: float = 150.0,
    col: str = "#F6EFE4",
    shade: str = "#E9DCCB",
    own: float = 0.50,
    e: bpy.types.Object | None = None,
) -> bpy.types.Object:
    """a sheet of ivory paper behind the window: fibres, faint clouds, and in pencil the plan of the window with the
    number of every test. e (from drawn()): the wave burns it away"""
    m, g, done = shader("W_PAPER")
    p = g.geo("Position") - WIN
    a = g.noise(p, 0.09, 4, 0.55)
    fib = g.noise(p * (1.0, 1.0, 7.0), 2.2, 5, 0.62)
    fi2 = g.noise(p * (6.0, 1.0, 1.0), 2.6, 5, 0.62)
    gr = g.noise(p, 46.0, 2, 0.5)
    k = g.clamp(0.42 * a + 0.26 * fib + 0.20 * fi2 + 0.12 * gr)
    c = g.mix(lin(shade), lin(col), g.step(0.30, 0.56, k))
    _ = g.len(p * (1.0, 0.0, 1.0))
    uv = p * (1.0 / (2 * window2d.PLAN_EXT * WIN_R))
    n_ = g.node("ShaderNodeTexImage", image=img(window2d.plan()), interpolation="Cubic", extension="CLIP")
    g.put(n_.inputs[0], g.xyz(uv.x + 0.5, uv.z + 0.5, 0.0))
    ln = g.call("ShaderNodeSeparateColor", {0: X(g, n_.outputs[0])})
    nf = g.node(
        t="ShaderNodeTexImage",
        image=img(window2d.plan().replace(".png", "_far.png")),
        interpolation="Linear",
        extension="CLIP",
    )
    g.put(nf.inputs[0], g.xyz(uv.x + 0.5, uv.z + 0.5, 0.0))
    ln = g.mix(ln, g.call("ShaderNodeSeparateColor", {0: X(g, nf.outputs[0])}) * 1.15, g.step(12.0, 28.0, g.cam()))
    c = g.mix(
        a=c,
        b=lin("#7A5C4C"),
        f=g.clamp(ln * 0.85)
        * g.step(0.2, 0.6, g.noise(p, 1.3, 3, 0.6), (0.55, 1.0))
        * g.step(0.25, 0.6, gr, (0.72, 1.0)),
    )
    h = g.noise(p, 9.0, 5, 0.65) * 0.004 + gr * 0.0009
    b = g.addsh(
        a=g.call("ShaderNodeBsdfDiffuse", {0: g.scale(c, 1.0 - own), 1: 0.6, 2: bump(g, h)}),
        b=g.emission(c, own * 0.93),
    )
    material_cycles(m).emission_sampling = "NONE"
    if e:
        b = _burn(g, b, e)
    me = bpy.data.meshes.new("PAPER")
    s = size / 2
    me.from_pydata([(-s, 0, -s), (s, 0, -s), (s, 0, s), (-s, 0, s)], [], [(0, 1, 2, 3)])
    return obj("PAPER", me, done(b), loc=(WIN[0], WIN[1] + y, WIN[2]))

def _burn(
    g: G,
    b: X,
    e: bpy.types.Object,
    centre: tuple[float, float, float] = WIN,
    glow: tuple[float, float, float] = (1.0, 0.46, 0.12),
) -> X:
    p = g.geo("Position")
    d = g.dist(p, centre) + (g.noise(p, 0.16, 4, 0.6) - 0.5) * 14.0
    fr = _prop(g, e, "front")
    edge = g.exp((d - fr) * (d - fr) * -0.9) * g.step(0.5, 4.0, fr)
    return g.addsh(g.mixsh(g.step(fr - 0.35, fr + 0.35, d), g.transparent(), b), g.emission(glow, edge * 2.6))

def drawn(
    objs: list[bpy.types.Object],
    centre: tuple[float, float, float] = WIN,
    name: str = "DRAWN",
    paper_: tuple[float, float, float] = (0.905, 0.850, 0.775),
    ink: tuple[float, float, float] = (0.030, 0.019, 0.016),
    glow: tuple[float, float, float] = (1.0, 0.46, 0.12),
) -> bpy.types.Object:
    """Everything in objs becomes an ink drawing on ivory outside a sphere round `centre`, the finished picture
    inside. Radius = es['front'] (metres, keyframe it) of the returned empty es.
    The edge of the wave burns in orange. The world follows with es['night'] 0..1 (see drawn_world)."""
    es = empty(name, centre)
    es["front"] = 0.0
    es["night"] = 0.0
    done: set[str] = set()
    for o in objs:
        for sl in o.material_slots:
            m = sl.material
            if m is None or m.name in done or not (nt := m.node_tree):
                continue
            done.add(m.name)
            out = bl.shown(nt)
            if out is None or not (real := bl.source(out.inputs["Surface"])):
                continue
            g = G(nt)
            p = g.geo("Position")
            n_ = g.geo("Normal")
            v = g.geo("Incoming")
            d = g.dist(p, centre) + (g.noise(p, 0.16, 4, 0.6) - 0.5) * 14.0
            fr = _prop(g, es, "front")
            k = g.step(fr - 0.35, fr + 0.35, d)
            fc = g.abs(g.dot(n_, v))
            far = g.step(30.0, 190.0, g.cam())
            ln = g.step(0.36, 0.20, fc) * (1.0 - far * 0.62)
            wash = g.step(-0.05, 0.12, g.dot(n_, (-0.55, -0.60, 0.58)), (0.86, 1.0))
            tooth = g.noise(p, 3.0, 5, 0.65)
            c = g.mix((*paper_, 1), (*ink, 1), ln * g.step(0.25, 0.55, tooth, (0.55, 0.95)))
            c = g.scale(c, wash * (0.96 + 0.07 * tooth))
            e = g.emission(c, 1.0)
            edge: Num = g.exp((d - fr) * (d - fr) * -0.9) * g.step(0.5, 4.0, fr)
            material_cycles(m).emission_sampling = "NONE"
            if o.name.startswith(("SEA", "floor", "C_bed", "SEABED")):
                d2 = d * 0.015
                k = g.step(fr - 0.35, fr + 0.35, d2)
                edge = 0.0
            sh = g.addsh(g.mixsh(k, X(g, real), e), g.emission(glow, edge * 2.6))
            _ = nt.links.new(sh.s, out.inputs["Surface"])
    return es

def drawn_world(
    e: bpy.types.Object,
    night_top: str = "#0B0A0C",
    night_low: str = "#3A2A1E",
    level: float = 0.5,
    paper_: tuple[float, float, float] = (0.905, 0.850, 0.775),
) -> None:
    """sky of drawn(): ivory paper that turns to night round the window. e['night']: 0 paper .. 1 night everywhere"""
    nt = tree(bl.world())
    nt.nodes.clear()
    o = nt.nodes.new("ShaderNodeOutputWorld")
    g = G(nt)
    d = g.scale(g.geo("Incoming"), -1.0)
    z = g.clamp(g.abs(d.z))
    n = g.scale(g.mix(lin(night_low), lin(night_top), g.pow(z, 0.42)), level)
    ax = Vector((0, 1, 0.30)).normalized()
    a = g.acos(g.clamp(g.dot(d, xyz(ax)), -1.0, 1.0)) * (1 / math.pi) + (g.noise(d, 2.6, 4, 0.6) - 0.5) * 0.10
    k = _prop(g, e, "night") * 1.25
    c = g.mix(n, (*paper_, 1), g.step(k - 0.10, k + 0.02, a))
    b = g.node("ShaderNodeBackground")
    g.put(b.inputs[0], c)
    _ = nt.links.new(b.outputs[0], o.inputs[0])

def cameras(*cuts: tuple[int, bpy.types.Object]) -> None:
    """[(first frame, camera object), ...]: hard cuts between cameras (no smear across the cut)"""
    order = sorted(cuts, key=lambda c: c[0])

    def sw(sc: bpy.types.Scene) -> None:
        c = ([k for k in order if k[0] <= sc.frame_current] or order[:1])[-1][1]
        if sc.camera != c:
            sc.camera = c  # setting it anew makes Blender sort the whole scene again, five times for a blurred picture

    bpy.app.handlers.frame_change_pre.append(sw)
    sw(scene())

def show(objs: list[bpy.types.Object], *spans: tuple[int, int]) -> None:
    """objs are only there during the given frame spans [(a,b),...]"""
    for o in objs:
        ks: set[int] = set()
        for a, b in spans:
            ks |= {a - 1, a, b, b + 1}
        for f in sorted(ks):
            o.hide_render = not any(a <= f <= b for a, b in spans)
            _ = o.keyframe_insert("hide_render", frame=f)

def ink_lines(
    objs: list[bpy.types.Object],
    es: bpy.types.Object,
    near: Callable[[F64], Bools] | None = None,
    angle: float = 34.0,
    width: float = 1.7,
    lens: float = 24.0,
    dist: float = 44.0,
    ink: tuple[float, float, float] = (0.030, 0.019, 0.016),
    name: str = "INKLINES",
    centre: tuple[float, float, float] = WIN,
) -> bpy.types.Object:
    """the sharp edges of objs as pen strokes, there as long as the wave of drawn() has not reached them. near(world
    points (n,2,3)) -> mask"""
    cache: dict[str, F64] = {}
    parts: list[F64] = []
    bl.refresh()
    for o in objs:
        me = bl.mesh(o)
        if me.name not in cache:
            bm = bmesh.new()
            bm.from_mesh(me)
            _ = bmesh.ops.remove_doubles(bm, verts=list(bm.verts), dist=1e-4)
            sharp = [
                (x.verts[0].co[:], x.verts[1].co[:])
                for x in bm.edges
                if (len(x.link_faces) != 2 or x.calc_face_angle(0) > math.radians(angle))
            ]
            bm.free()
            cache[me.name] = np.array(sharp, float).reshape(-1, 2, 3)
        e = cache[me.name]
        if not len(e):
            continue
        ms = np.array(o.matrix_world)
        q: F64 = e @ ms[:3, :3].T + ms[:3, 3]
        parts.append(q[near(q)] if near else q)
    ps = np.concatenate(parts)
    l_ = np.linalg.norm(ps[:, 1] - ps[:, 0], axis=1)
    ps = ps[l_ > 0.02]
    if not len(ps):
        say("INK: no edges")
        return empty(name)
    cu = bpy.data.hair_curves.new(name)
    cu.add_curves([2] * len(ps))
    bl.fill(cu.position_data, "vector", ps.astype("f4").ravel())
    cu.set_types(type="POLY")
    r = np.repeat(np.full(len(ps), width * 0.5 * dist * 36 / lens / 2560), 2)
    width_ = bl.layer_of(cu, "radius") if "radius" in cu.attributes else bl.layer(cu, "radius", "FLOAT", "POINT")
    width_.data.foreach_set("value", r.astype("f4"))
    m, g, done = shader("M_" + name)
    x_ = g.geo("Position")
    d = g.dist(x_, centre) + (g.noise(x_, 0.16, 4, 0.6) - 0.5) * 14.0
    fr = _prop(g, es, "front")
    k = g.step(fr - 0.35, fr + 0.35, d) * g.step(0.22, 0.5, g.noise(x_, 1.6, 4, 0.65), (0.45, 1.0))
    material_cycles(m).emission_sampling = "NONE"
    _ = done(g.mixsh(k, g.transparent(), g.emission((*ink, 1), 1.0)))
    _ = cu.materials.append(m)
    o = bpy.data.objects.new(name, cu)
    scene().collection.objects.link(o)
    o.visible_shadow = False
    bl.curves_cycles(scene()).shape = "THICK_LINEAR"
    say("INK", len(ps), "edges")
    return o

# ------------------------------------------------------------------ writing with light
class Letter(NamedTuple):
    """How far a letter moves the pen on, and its strokes; em = 1: x-height .46, ascender .74, digits .64."""

    advance: float
    strokes: list[list[tuple[float, float]]]

GLYPH: Final[dict[str, Letter]] = {
    "l": Letter(0.30, [[(0.10, 0.74), (0.10, 0.12), (0.13, 0.03), (0.20, 0.0), (0.25, 0.02)]]),
    "i": Letter(0.27, [[(0.10, 0.46), (0.10, 0.10), (0.13, 0.02), (0.20, 0.0)], [(0.10, 0.600), (0.10, 0.645)]]),
    "g": Letter(
        advance=0.50,
        strokes=[
            [
                (0.40, 0.40),
                (0.33, 0.45),
                (0.24, 0.46),
                (0.12, 0.41),
                (0.07, 0.28),
                (0.10, 0.13),
                (0.20, 0.05),
                (0.31, 0.09),
                (0.39, 0.20),
            ],
            [(0.405, 0.46), (0.40, 0.10), (0.38, -0.12), (0.29, -0.21), (0.16, -0.21), (0.08, -0.16)],
        ],
    ),
    "h": Letter(
        advance=0.50,
        strokes=[
            [(0.09, 0.74), (0.09, 0.0)],
            [(0.09, 0.26), (0.15, 0.40), (0.26, 0.46), (0.36, 0.42), (0.40, 0.30), (0.40, 0.0)],
        ],
    ),
    "t": Letter(
        advance=0.40,
        strokes=[
            [(0.17, 0.64), (0.17, 0.14), (0.20, 0.04), (0.28, 0.0), (0.35, 0.03)],
            [(0.05, 0.46), (0.33, 0.46)],
        ],
    ),
    "=": Letter(0.52, [[(0.07, 0.36), (0.45, 0.36)], [(0.07, 0.18), (0.45, 0.18)]]),
    "0": Letter(
        advance=0.50,
        strokes=[
            [
                (
                    0.25 + 0.18 * math.cos(math.pi / 2 + 2 * math.pi * k / 28),
                    0.32 + 0.32 * math.sin(math.pi / 2 + 2 * math.pi * k / 28),
                )
                for k in range(29)
            ]
        ],
    ),
    "1": Letter(0.50, [[(0.13, 0.50), (0.27, 0.64)], [(0.27, 0.64), (0.27, 0.0)]]),
    " ": Letter(0.30, []),
}

def light_ink(
    name: str = "W_INKLIGHT", core: str = "#FFF1D6", edge: str = "#FF9A3C", level: float = 1.0, hot: float = 5.5
) -> bpy.types.Material:
    """light that has body: white in the middle of the stroke, orange towards its edge; brightness through the object
    colour (r)"""
    m, g, done = shader(name)
    fc = g.abs(g.dot(g.geo("Normal"), g.geo("Incoming")))
    oc = g.node("ShaderNodeObjectInfo")
    a = g.call("ShaderNodeSeparateColor", {0: X(g, oc.outputs["Color"])})
    c = g.mix(lin(edge), lin(core), g.step(0.35, 0.95, fc))
    material_cycles(m).emission_sampling = "NONE"
    return done(
        g.mixsh(
            f=g.step(0.0, 0.10, a),
            a=g.transparent(),
            b=g.emission(c, a * level * g.step(0.0, 1.0, fc, (0.55, 1.0)) * hot),
        )
    )

def stroke(
    name: str, ps: Sequence[Vec], r: float, mat: bpy.types.Material, taper: float = 0.25, smooth: bool = True
) -> bpy.types.Object:
    """round 3D stroke through world points; bevel_factor_end can be keyed to write it"""
    qs = (
        char_rig.smooth_path(np.array(ps, float), max(10, len(ps) * 7))
        if smooth and len(ps) > 2
        else np.linspace(np.array(ps[0], float), np.array(ps[-1], float), 10)
    )
    cu = bpy.data.curves.new(name, "CURVE")
    cu.dimensions = "3D"
    cu.bevel_depth = r
    cu.bevel_resolution = 5
    cu.use_fill_caps = True
    sp = cu.splines.new("POLY")
    sp.points.add(len(qs) - 1)
    n = len(qs)
    for k, q in enumerate(qs):
        u = k / (n - 1)
        sp.points[k].co = (*q, 1)
        sp.points[k].radius = 1 - taper * (1 - min(1, min(u, 1 - u) / 0.12) ** 0.5) * 0.9 + 0.12 * math.sin(math.pi * u)
    _ = cu.materials.append(mat)
    o = bpy.data.objects.new(name, cu)
    scene().collection.objects.link(o)
    o.visible_shadow = False
    o.color = (1, 0, 0, 1)
    return o

@dataclass(slots=True, frozen=True)
class Writing:
    """A line of code as strokes of light: the strokes of every letter, where each letter begins (in em), and how the
    line lies in the world."""

    strokes: list[list[bpy.types.Object]]
    starts: list[float]
    width: float
    mat: bpy.types.Material
    origin: Vector
    right: Vector
    up: Vector
    em: float

    def at(self, k: int, p: tuple[float, float]) -> Vector:
        """Return the world point p of letter k."""
        return self.origin + self.right * ((self.starts[k] + p[0]) * self.em) + self.up * (p[1] * self.em)

def write_light(
    text: str,
    origin: Vec,
    right: Vec,
    up: Vec = (0, 0, 1),
    em: float = 0.16,
    r: float = 0.0052,
    mat: bpy.types.Material | None = None,
    name: str = "INK",
) -> Writing:
    """a line of code as strokes of light"""
    mat = mat or light_ink()
    o = Vector(xyz(origin))
    r_, u = Vector(xyz(right)).normalized(), Vector(xyz(up)).normalized()
    x = 0.0
    out: list[list[bpy.types.Object]] = []
    x0: list[float] = []
    for k, ch in enumerate(text):
        letter = GLYPH[ch]
        x0.append(x)
        out.append(
            [
                stroke(
                    name=f"{name}{k}_{j}",
                    ps=[o + r_ * ((x + a) * em) + u * (b * em) for a, b in q],
                    r=r,
                    mat=mat,
                    smooth=ch not in "=1" and len(q) > 2,
                    taper=0.25 if len(q) > 2 else 0.02,
                )
                for j, q in enumerate(letter.strokes)
            ]
        )
        x += letter.advance + 0.075
    return Writing(strokes=out, starts=x0, width=x * em, mat=mat, origin=o, right=r_, up=u, em=em)

def face_once(
    track: FaceTrack,
    f0: int,
    f1: int,
    px: int = 2560,
    regions: tuple[str | None, ...] = (None,),
    tag: str = "face",
) -> str:
    """bake_face, but only once: several processes render a shot, the first one paints, the others wait and use the
    same pictures. -> folder for face.apply_face"""
    from char.lib import face

    look = repr((sorted((k, repr(x)) for k, x in track.items()), f0, f1, px, face.version()))
    out = f"{ROOT}/shots/_win/{tag}_{hashlib.md5(look.encode()).hexdigest()[:10]}"
    os.makedirs(out, exist_ok=True)
    for r in regions:
        n = r or "full"
        done, lock = f"{out}/DONE_{n}", f"{out}/LOCK_{n}"
        t = time.time()
        while not os.path.exists(done):
            try:
                os.mkdir(lock)
            except FileExistsError:
                if time.time() - t > 300:
                    os.rmdir(lock)
                    t = time.time()  # the painter died
                time.sleep(1.0)
                continue
            try:
                _ = face.bake_face(track, f0, f1, out, px=px if r is None else int(px * 0.67), region=r)
                _ = Path(done).write_text("ok")
            finally:
                os.rmdir(lock)
    return out
