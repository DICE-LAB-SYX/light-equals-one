from __future__ import annotations

from collections.abc import Callable, Hashable, Iterator, Sequence
import ctypes
from dataclasses import dataclass
import math
import os
import re
import subprocess
import sys
import time
import traceback
from types import CodeType
from typing import Final, Literal, cast, final

from char.lib import toon
from common.bl import (
    exact,
    material_cycles,
    mesh,
    number,
    pose,
    put,
    read,
    scene,
    scene_cycles,
    setup,
    source,
    tree,
    value,
    world_cycles,
)
from common.kinds import Bools
from common.say import say

import bmesh
import bpy
from mathutils import Matrix, Quaternion
import numpy as np

type Number = Callable[[float], float]
type Feeds = dict[int, tuple[bpy.types.Node, bpy.types.NodeSocket]]

_off: Final[str] = os.environ.get("LEAN", "")
MANY: Final[int] = 20000  # triangles: a glowing material with more than that is a painted surface, not a lamp
ASK: Final[frozenset[str]] = frozenset()  # steps that are only taken when asked for (LEAN=+name)
# {shot: (first, last frame)} whose haze may be sampled in one portion (batches). Empty on purpose: S07 and S21 pass
# 45 dB and equal depth and are a fifth faster, but in the finished film calm stone boils more, up to a fifth where
# the camera rests, 3 to 6 % elsewhere. LEAN=+batches switches it on for previews
HAZE: Final[dict[str, tuple[int, int]]] = {}

def on(name: str) -> bool:
    ls = _off.split(",")
    return _off != "0" and "-" + name not in ls and (name not in ASK or "+" + name in ls)

def _out(nt: bpy.types.ShaderNodeTree) -> bpy.types.Node | None:
    return next((n for n in nt.nodes if isinstance(n, bpy.types.ShaderNodeOutputMaterial) and n.is_active_output), None)

def _inside(n: bpy.types.Node) -> bpy.types.ShaderNodeTree | None:
    """the shader tree a group node stands for"""
    return n.node_tree if isinstance(n, bpy.types.ShaderNodeGroup) else None

def _glows(nt: bpy.types.ShaderNodeTree | None, seen: set[bpy.types.ShaderNodeTree] | None = None) -> bool:
    """does the tree hold a node that gives off light?"""
    seen = set() if seen is None else seen
    if nt is None or nt in seen:
        return False
    seen.add(nt)
    for n in nt.nodes:
        if n.type == "EMISSION":
            return True
        if n.type == "BSDF_PRINCIPLED" and (
            n.inputs["Emission Strength"].is_linked or number(n.inputs["Emission Strength"]) > 0
        ):
            return True
        if n.type == "GROUP" and _glows(_inside(n), seen):
            return True
    return False

def her_meshes() -> list[bpy.types.Object]:
    # drawn with toon.py and moved by her bones (not the baton: that one is a lamp)
    return [
        o
        for o in bpy.data.objects
        if o.type == "MESH"
        and any(isinstance(m, bpy.types.ArmatureModifier) and m.object and "chains" in m.object for m in o.modifiers)
    ]

def lights() -> int:
    dg = bpy.context.evaluated_depsgraph_get()
    cand = {
        m
        for m in bpy.data.materials
        if m.node_tree and material_cycles(m).emission_sampling == "AUTO" and _glows(m.node_tree)
    }
    many = cand & {m for o in her_meshes() for m in mesh(o).materials if m}
    if rest := cand - many:
        # triangles a glowing material has in the whole scene: as modelled and after the modifiers, whichever is more
        modelled: dict[bpy.types.ID, int] = {}
        modified: dict[bpy.types.ID, int] = {}
        for o in bpy.data.objects:
            if o.type != "MESH":
                continue
            for c, x in ((modelled, o), (modified, o.evaluated_get(dg))):
                me = mesh(x)
                t = len(me.loops) - 2 * len(me.polygons)
                for m in {y.material.original for y in x.material_slots if y.material and y.material.original} & rest:
                    c[m] = c.get(m, 0) + t
        many |= {m for m in rest if max(modelled.get(m, 0), modified.get(m, 0)) > MANY}
    for m in many:
        material_cycles(m).emission_sampling = "NONE"
        m.update_tag()
    return len(many)

def _trees() -> list[bpy.types.ShaderNodeTree]:
    groups = [g for g in bpy.data.node_groups if isinstance(g, bpy.types.ShaderNodeTree)]
    owners = (*bpy.data.materials, *bpy.data.worlds, *bpy.data.lights)
    return groups + [i.node_tree for i in owners if i.node_tree]

def _socket(nt: bpy.types.ShaderNodeTree, d: bpy.types.FCurve) -> bpy.types.NodeSocket | None:
    """the socket a driver belongs to, or None"""
    if not d.data_path.endswith(".default_value") or not d.data_path.startswith("nodes["):
        return None
    try:
        found: object = nt.path_resolve(d.data_path[:-14])
    except ValueError:
        return None
    return found if isinstance(found, bpy.types.NodeSocket) else None

def _hers() -> list[bpy.types.ShaderNodeTree]:
    """the shader trees of her drawing, groups included"""
    ts: list[bpy.types.ShaderNodeTree] = []

    def walk(nt: bpy.types.ShaderNodeTree) -> None:
        if nt in ts:
            return
        ts.append(nt)
        for n in nt.nodes:
            if inner := _inside(n):
                walk(inner)

    for m in dict.fromkeys(m for o in her_meshes() for m in mesh(o).materials if m and m.node_tree):
        walk(tree(m))
    return ts

def _driver(d: bpy.types.FCurve) -> bpy.types.Driver:
    if d.driver is None:
        raise ValueError(f"{d.data_path} has no driver")
    return d.driver

def _replace(nt: bpy.types.ShaderNodeTree, q: bpy.types.NodeSocket, out: bpy.types.NodeSocket) -> None:
    """what came from q, or went into it as a number, comes from `out`"""
    if q.is_output:
        for t in [item.to_socket for item in q.links or ()]:
            if t:
                _ = nt.links.new(out, t)
    else:
        _ = nt.links.new(out, q)

def _straight(e: str) -> tuple[float, float] | None:
    """(a, b) of an expression that is nothing but a * frame + b"""
    frames = (0, 1, 2, 1000, 3218)
    try:
        v = [float(eval(e, {"__builtins__": {}}, {"frame": float(f)})) for f in frames]
    except Exception:
        return None
    k, c = v[1] - v[0], v[0]
    if any(abs(c + k * f - x) > 1e-9 * max(1.0, abs(x)) for f, x in zip(frames, v, strict=True)):
        return None
    return k, c

def clock() -> int:
    n = 0
    # Cycles builds a material with this node anew for every picture: right for a stone, dear for her 80 materials;
    # there the time comes as a number of the object (Light)
    ts = set(_hers()) if on("light") else set[bpy.types.ShaderNodeTree]()
    for nt in _trees():
        ad = nt.animation_data
        if not ad or nt in ts:
            continue
        now: bpy.types.NodeSocket | None = None
        for d in list(ad.drivers):
            r = _driver(d)
            if r.type != "SCRIPTED" or len(r.variables) or "frame" not in r.expression or d.modifiers:
                continue
            q = _socket(nt, d)
            if q is None or q.type != "VALUE" or (line := _straight(r.expression)) is None:
                continue
            if now is None:
                now = nt.nodes.new("GeometryNodeInputSceneTime").outputs["Frame"]
            out = now
            k, c = line
            if k != 1.0 or c:
                m = setup(nt.nodes.new("ShaderNodeMath"), operation="MULTIPLY_ADD")
                _ = nt.links.new(now, m.inputs[0])
                put(m.inputs[1], k)
                put(m.inputs[2], c)
                out = m.outputs[0]
            ad.drivers.remove(d)
            n += 1
            _replace(nt, q, out)
    return n

def _moves(i: bpy.types.ID) -> bpy.types.AnimData | None:
    """what animates a data block of any kind"""
    ad: object = getattr(i, "animation_data", None)
    return ad if isinstance(ad, bpy.types.AnimData) else None

def _bag(ad: bpy.types.AnimData) -> bpy.types.ActionChannelbag | None:
    from bpy_extras import anim_utils

    if ad.action is None or ad.action_slot is None:
        return None
    return anim_utils.action_get_channelbag_for_slot(ad.action, ad.action_slot)

def curve_of(i: bpy.types.ID, path: str) -> bpy.types.FCurve | Literal[False] | None:
    """the f-curve on this property of a data block, None if there is none, False if something else moves it"""
    if path == '["pxk"]':
        return False  # size of a pixel: toon.pixel() writes it before every picture
    if not (ad := _moves(i)):
        return None

    def hit(c: bpy.types.FCurve) -> bool:
        return c.data_path == path or path == f"{c.data_path}[{c.array_index}]"

    if any(hit(d) for d in ad.drivers) or len(ad.nla_tracks):
        return False
    if not ad.action:
        return None
    b = _bag(ad)
    return False if b is None else next((c for c in b.fcurves if hit(c)), None)

def _stands(i: bpy.types.ID, path: str) -> float:
    return float(cast(float, i.path_resolve(path)))

def _number(i: bpy.types.ID, path: str, deep: int = 0) -> Number | None:
    """a property as a function of the frame: from its f-curve, from its own driver, or as it stands (then it is read
    anew every time). None if we cannot tell"""
    if c := curve_of(i, path):
        return c.evaluate
    if c is None or path == '["pxk"]':
        return lambda _f: _stands(i, path)
    if not (ad := _moves(i)):
        return None
    ds = [d for d in ad.drivers if d.data_path == path or path == f"{d.data_path}[{d.array_index}]"]
    if len(ad.nla_tracks) or len(ds) != 1 or deep > 3:
        return None
    return _formula(ds[0], deep + 1)

def _own(v: bpy.types.DriverVariable) -> bpy.types.ID | None:
    """the data block a variable reads one of its own properties from"""
    t = v.targets[0]
    return t.id if v.type == "SINGLE_PROP" and OWN.match(t.data_path) else None

def _formula(d: bpy.types.FCurve, deep: int = 0) -> Number | None:
    """a driver as a function of the frame, None if it is more than a formula of plain properties"""
    r = _driver(d)
    if r.type != "SCRIPTED" or d.modifiers or "self" in r.expression:
        return None
    vs: dict[str, Number] = {}
    for v in r.variables:
        if (i := _own(v)) is None or (g := _number(i, v.targets[0].data_path, deep)) is None:
            return None
        vs[v.name] = g
    code = compile(r.expression, "driver", "eval")
    return lambda f: float(eval(code, ENV, {"frame": float(f), **{n: g(f) for n, g in vs.items()}}))

# a property of the data block itself, not of something it points to
OWN: Final[re.Pattern[str]] = re.compile(r'^(\["[^"\\]+"\]|[a-z_]+(\[\d+\])?)$')
# what a driver expression may call
ENV: Final[dict[str, object]] = {
    **{k: v for k, v in vars(math).items() if k[0] != "_"},
    **{"min": min, "max": max, "abs": abs, "pow": pow, "round": round, "int": int, "float": float},
    "__builtins__": {},
}

def _plain(nt: bpy.types.ShaderNodeTree, d: bpy.types.FCurve, time: bool = False) -> bpy.types.NodeSocket | None:
    """a driver we can work out ourselves: one number, from properties of data blocks (and the frame, if allowed) ->
    socket, or None"""
    r = _driver(d)
    q = _socket(nt, d)
    if (
        q is None
        or q.type != "VALUE"
        or r.type != "SCRIPTED"
        or "self" in r.expression
        or d.modifiers
        or ("frame" in r.expression and not time)
        or not (len(r.variables) or time)
    ):
        return None
    return q if all(_own(v) or _turn(v) for v in r.variables) else None

ROT: Final[dict[str, int]] = {"ROT_W": 0, "ROT_X": 1, "ROT_Y": 2, "ROT_Z": 3}

def _turn(v: bpy.types.DriverVariable) -> bpy.types.Object | None:
    """the rig whose bone a variable reads the rotation of"""
    t = v.targets[0]
    if (
        v.type == "TRANSFORMS"
        and t.transform_type in ROT
        and t.rotation_mode == "QUATERNION"
        and t.transform_space == "WORLD_SPACE"
        and isinstance(t.id, bpy.types.Object)
        and t.id.type == "ARMATURE"
        and t.bone_target in pose(t.id).bones
    ):
        return t.id
    return None

def still(fs: Sequence[int]) -> int:
    """fs: every frame that may be rendered"""
    n = 0
    known: dict[tuple[bpy.types.ID, str], float | None] = {}

    def fixed(i: bpy.types.ID, path: str) -> float | None:
        """the one value of a property that never changes, or None"""
        if (i, path) not in known:
            c = curve_of(i, path)
            known[i, path] = None
            if c:
                v = {c.evaluate(f) for f in fs}
                known[i, path] = v.pop() if len(v) == 1 else None
            elif c is None:
                known[i, path] = _stands(i, path)
        return known[i, path]

    def result(r: bpy.types.Driver) -> float | None:
        given: dict[str, object] = {}
        for x in r.variables:
            if (i := x.targets[0].id) is None:
                return None
            given[x.name] = fixed(i, x.targets[0].data_path)
        return None if None in given.values() else float(eval(r.expression, ENV, given))

    for nt in _trees():
        ad = nt.animation_data
        if not ad:
            continue
        for d in list(ad.drivers):
            q = _plain(nt, d)
            r = _driver(d)
            if q is None or any(v.type != "SINGLE_PROP" for v in r.variables):
                continue
            try:
                w = result(r)
            except Exception:
                continue
            if w is None:
                continue
            ad.drivers.remove(d)
            put(q, w)
            n += 1
    return n

@final
@dataclass(slots=True, frozen=True)
class _Job:
    """a socket that moves: what it is (sockets that show the same share one number), its value at a frame, the driver
    to take away"""

    socket: bpy.types.NodeSocket
    key: Hashable
    number: Number
    driver: bpy.types.FCurve | None

@final
class Light:
    """The numbers that do move (her key light, the pixel size while the lens zooms, the axes of her head, a pulse of
    light keyed inside the drawing) come to her drawing as numbers of the object instead of drivers
    inside about 80 materials: with drivers Cycles takes 80 materials with 500 nodes each apart and puts them together
    again for every picture (.35 s, twice that on a busy machine)."""

    def __init__(self, fs: Sequence[int]) -> None:
        self.ch: list[Number] = []
        self.key: dict[Hashable, int] = {}
        self.last: list[float] | None = None
        self.users: list[bpy.types.Object] = []
        self.left: list[str] = []
        self.q: dict[tuple[str, str], Quaternion] = {}
        self.f0: int = fs[0]
        self.n: int = 0
        done: set[bpy.types.ShaderNodeTree] = set()
        for nt in _hers():
            j = self.jobs(nt)
            if j is None:
                self.left.append(nt.name)
                continue  # something in here we do not understand: leave this tree as it is
            if j:
                self.convert(nt, j)
                done.add(nt)
        if not done:
            return
        uses: dict[bpy.types.ShaderNodeTree, bool] = {}

        def has(nt: bpy.types.ShaderNodeTree | None) -> bool:
            if nt is None:
                return False
            if nt not in uses:
                uses[nt] = nt in done or any(has(_inside(n)) for n in nt.nodes)
            return uses[nt]

        def mats_of(o: bpy.types.Object) -> Iterator[bpy.types.Material]:
            for x in o.material_slots:
                if x.material:
                    yield x.material
            for m in o.modifiers:
                if isinstance(m, bpy.types.NodesModifier) and m.node_group:
                    yield from self.set_in(m.node_group, set())

        self.users = [o for o in bpy.data.objects if o.type in SOLID and any(has(m.node_tree) for m in mats_of(o))]

    def set_in(self, g: bpy.types.NodeTree, seen: set[bpy.types.NodeTree]) -> Iterator[bpy.types.Material]:
        """the materials that geometry nodes give to what they make"""
        if g in seen:
            return
        seen.add(g)
        for n in g.nodes:
            for i in n.inputs:
                if i.type == "MATERIAL" and isinstance(m := value(i), bpy.types.Material):
                    yield m
            if isinstance(n, bpy.types.GeometryNodeGroup) and n.node_tree:
                yield from self.set_in(n.node_tree, seen)

    def given(self, v: bpy.types.DriverVariable) -> tuple[Number, Hashable] | None:
        """(a variable of a driver as a function of the frame, what it reads), None if we cannot tell"""
        t = v.targets[0]
        if rig := _turn(v):
            bone, k = t.bone_target, ROT[t.transform_type]
            return lambda _f: self.turn(rig, bone)[k], (rig, bone, t.transform_type)
        if t.id is None or (g := _number(t.id, t.data_path)) is None:
            return None
        return g, (t.id, t.data_path)

    def jobs(self, nt: bpy.types.ShaderNodeTree) -> list[_Job] | None:
        """everything that moves in this tree, None if there is something we do not understand"""
        ad = nt.animation_data
        js: list[_Job] = []
        if not ad:
            return js
        if len(ad.nla_tracks):
            return None
        for d in ad.drivers:
            q = _plain(nt, d, True)
            if q is None:
                return None
            r = _driver(d)
            vs: dict[str, Number] = {}
            names: list[Hashable] = [r.expression]
            for v in r.variables:
                if (g := self.given(v)) is None:
                    return None
                vs[v.name] = g[0]
                names.append((v.name, g[1]))
            code = compile(r.expression, "driver", "eval")

            def fn(f: float, vs: dict[str, Number] = vs, code: CodeType = code) -> float:
                return float(eval(code, ENV, {"frame": float(f), **{n: g(f) for n, g in vs.items()}}))

            try:
                _ = fn(self.f0)
            except Exception:
                return None
            js.append(_Job(q, tuple(names), fn, d))
        if ad.action:
            b = _bag(ad)
            for c in b.fcurves if b else ():
                q = _socket(nt, c)
                if q is None or q.type != "VALUE":
                    return None
                # not by the name of the tree: every material calls its nodes the same
                js.append(_Job(q, ("curve", c.as_pointer()), c.evaluate, None))
        return js

    def turn(self, rig: bpy.types.Object, bone: str) -> Quaternion:
        k = (rig.name, bone)
        if k not in self.q:
            self.q[k] = (rig.matrix_world @ pose(rig).bones[bone].matrix).to_quaternion()
        return self.q[k]

    def convert(self, nt: bpy.types.ShaderNodeTree, js: Sequence[_Job]) -> None:
        if (ad := nt.animation_data) is None:
            return
        at: dict[int, bpy.types.Node] = {}
        keep = ad.action
        for job in js:
            if job.key not in self.key:
                self.key[job.key] = len(self.ch)
                self.ch.append(job.number)
            i = self.key[job.key]
            p = i // 3
            if p not in at:
                a = setup(nt.nodes.new("ShaderNodeAttribute"), attribute_type="OBJECT", attribute_name=f"lk{p}")
                at[p] = nt.nodes.new("ShaderNodeSeparateXYZ")
                _ = nt.links.new(a.outputs["Vector"], at[p].inputs[0])
            if job.driver is not None:
                ad.drivers.remove(job.driver)
            _replace(nt, job.socket, at[p].outputs[i % 3])
            self.n += 1
        if keep:
            keep.use_fake_user = True
            ad.action = None  # its curves are read by us from now on

    def go(self, f: int) -> None:
        if not self.users:
            return
        self.q = {}
        v = [float(c(f)) for c in self.ch]
        v += [0.0] * (-len(v) % 3)
        if v == self.last:
            return
        self.last = v
        for o in self.users:
            for p in range(len(v) // 3):
                o[f"lk{p}"] = v[3 * p : 3 * p + 3]
            o.update_tag(refresh={"OBJECT"})

@final
@dataclass(slots=True, frozen=True)
class _Film:
    """a sequence of images: path before the number, places of the number, path behind it; first film frame, how many
    images there are, whether they start again; what is added to the number"""

    image: bpy.types.Image
    before: str
    places: int
    behind: str
    start: int
    length: int
    again: bool
    offset: int | Callable[[int], int]

    def path(self, f: int) -> str:
        c = f - self.start + 1
        c = ((c - 1) % self.length) + 1 if self.again else min(max(c, 0), self.length)
        n = c + (self.offset(f) if callable(self.offset) else self.offset)
        return f"{self.before}{n:0{self.places}d}{self.behind}"

@final
class Films:
    """A single image sequence anywhere (her drawn face, the slides of the rose window, the water map) makes Cycles
    build every material, every lamp and the map of the sky anew for every picture.
    A still image that we exchange ourselves is the same picture, and only the material it belongs to is touched."""

    def __init__(self) -> None:
        self.films: list[_Film] = []
        self.im: dict[Hashable, bpy.types.Image] = {}
        for nt in _trees():
            for n in nt.nodes:
                if isinstance(n, (bpy.types.ShaderNodeTexImage, bpy.types.ShaderNodeTexEnvironment)):
                    self.take(nt, n)

    def take(
        self, nt: bpy.types.ShaderNodeTree, n: bpy.types.ShaderNodeTexImage | bpy.types.ShaderNodeTexEnvironment
    ) -> None:
        image, u = n.image, n.image_user
        if not image or image.source != "SEQUENCE" or image.packed_file:
            return
        p = bpy.path.abspath(image.filepath, library=image.library)
        m = re.match(r"^(.*?)(\d+)(\D*)$", p.replace("\\", "/"))
        ad = nt.animation_data
        way = f'nodes["{n.name}"].image_user.'
        if not m or not u.use_auto_refresh or (ad and ad.action and _keyed(ad, way)):
            return
        k: int | Callable[[int], int] = int(u.frame_offset)
        if ad and (ds := [d for d in ad.drivers if d.data_path.startswith(way)]):
            g = _formula(ds[0]) if len(ds) == 1 and ds[0].data_path.endswith(".frame_offset") else None
            if g is None:
                return
            k = _whole(g)
            ad.drivers.remove(ds[0])
        t = (int(u.frame_start), int(u.frame_duration), bool(u.use_cyclic))
        w = (image.name_full, m.groups(), t, tuple(k(f) for f in (0, 7, 1000, 2003)) if callable(k) else k)
        if w not in self.im:
            q = exact(image.copy(), bpy.types.Image)
            q.source = "FILE"
            self.im[w] = q
            film = _Film(
                image=q,
                before=m[1],
                places=len(m[2]),
                behind=m[3],
                start=t[0],
                length=t[1],
                again=t[2],
                offset=k,
            )
            self.films.append(film)
        n.image = self.im[w]

    def go(self, f: int) -> None:
        for film in self.films:
            # only the path changes: another picture in the node would make Blender sort the whole scene again
            if film.image.filepath != (p := film.path(f)):
                film.image.filepath = p

def _whole(g: Number) -> Callable[[int], int]:
    return lambda f: int(g(f))

def _keyed(ad: bpy.types.AnimData, way: str) -> bool:
    b = _bag(ad)
    return b is None or any(c.data_path.startswith(way) for c in b.fcurves)

@final
class Parts:
    """Blender works on many meshes at a time but on each one with a single thread. The hair at her back is one mesh
    of 94 loose locks, everything else waits for it: .25 s, four times for a blurred picture.
    So the big meshes that fall into loose pieces are dealt out over several objects, neighbours together. Every piece
    stays as it is, vertex by vertex."""

    SIZE: Final[int] = 8000  # faces

    def __init__(self) -> None:
        self.parts: list[list[bpy.types.Object]] = []
        try:
            from scipy.sparse import coo_matrix
            from scipy.sparse.csgraph import connected_components
        except ImportError:
            return
        big = [o for o in her_meshes() if len(mesh(o).polygons) >= 1.5 * self.SIZE]
        seen = bpy.data.user_map(subset=big) if big else {}
        for o in big:
            me = mesh(o)
            nf = len(me.polygons)
            if (
                me.users > 1
                or me.shape_keys
                or not o.users_collection
                or any(not isinstance(u, (bpy.types.Collection, bpy.types.Scene)) for u in seen.get(o, ()))
            ):
                continue  # something else looks at this mesh (the wire drawing of S17 and S18): it has to stay whole
            n = len(me.vertices)
            es = np.empty(len(me.edges) * 2, np.int32)
            read(me.edges, "vertices", es)
            es = es.reshape(-1, 2)
            k, lab = connected_components(coo_matrix((np.ones(len(es), np.int8), (es[:, 0], es[:, 1])), (n, n)), False)
            ps = np.empty(n * 3, np.float32)
            read(me.vertices, "co", ps)
            ps = ps.reshape(-1, 3)
            w = np.bincount(lab, minlength=k)
            c = np.stack([np.bincount(lab, ps[:, i], k) / w for i in range(3)], 1)
            m = min(round(nf / self.SIZE), k)
            if m < 2 or w.max() > 0.7 * n:
                continue
            order = np.argsort(np.arctan2(c[:, 0] - c[:, 0].mean(), c[:, 1] - c[:, 1].mean()), kind="stable")
            cum = np.cumsum(w[order])
            part = np.empty(k, int)
            part[order] = np.minimum(((cum - w[order] / 2) * m / n).astype(int), m - 1)
            part = part[lab]
            if len(set(part.tolist())) < 2:
                continue
            twins = [o]
            for j in range(1, m):
                q = exact(o.copy(), bpy.types.Object)
                q.data = exact(me.copy(), bpy.types.Mesh)
                q.name = f"{o.name}#{j}"
                for x in o.users_collection:
                    x.objects.link(q)
                twins.append(q)
            for j, q in enumerate(twins):
                self.keep(mesh(q), part == j)
            self.parts.append(twins)

    @staticmethod
    def keep(me: bpy.types.Mesh, mask: Bools) -> None:
        bm = bmesh.new()
        bm.from_mesh(me)
        bm.verts.ensure_lookup_table()
        bmesh.ops.delete(bm, geom=[v for v, k in zip(bm.verts, mask, strict=True) if not k], context="VERTS")
        bm.to_mesh(me)
        bm.free()

    def follow(self) -> None:
        """scripts that switch a modifier or hide a mesh know only the first piece: the others do as it does"""
        for o, *qs in self.parts:
            for q in qs:
                if q.hide_render != o.hide_render:
                    q.hide_render = o.hide_render
                for a, b in zip(o.modifiers, q.modifiers, strict=False):
                    if a.show_render != b.show_render:
                        b.show_render = a.show_render

@final
class Blur:
    """For a blurred picture Cycles asks for the scene a little before and a little after, and at last sends it back
    to the middle of the picture, although nothing is read from it any more. On this way back her meshes
    are let off their bones, folds and ink: that saves one of four rounds."""

    def __init__(self) -> None:
        self.hers: list[bpy.types.Object] = her_meshes()
        self.off: list[bpy.types.Modifier] = []
        self.busy: bool = False
        self.seen: int = 0
        bpy.app.handlers.frame_change_pre.append(self.step)

    def start(self) -> None:
        self.busy, self.seen = True, 0

    def step(self, sc: bpy.types.Scene, *_: bpy.types.Depsgraph | None) -> None:
        if not self.busy or not sc.render.use_motion_blur or sc.render.motion_blur_position == "END":
            return
        if abs(sc.frame_subframe) > 1e-6:
            # shutter round the frame: frame, before, after, back. Shutter from the frame on (START): frame, middle,
            # frame again, end, back
            self.seen += 1
        elif self.seen > 1 and not self.off:
            for o in self.hers:
                for m in o.modifiers:
                    if m.show_render:
                        m.show_render = False
                        self.off.append(m)

    def stop(self) -> None:
        self.busy = False
        for m in self.off:
            m.show_render = True
        self.off = []

def frame(s: bpy.types.Scene, f: int) -> None:
    """before every picture, after the frame change"""
    if _NOW.films:
        _NOW.films.go(f)
    if _NOW.light:
        toon.pixel(s)
        _NOW.light.go(f)
    if _NOW.parts:
        _NOW.parts.follow()
    if _NOW.shadows:
        _ = _NOW.shadows.go()
    if _NOW.blur:
        _NOW.blur.start()

def done() -> None:
    """after every picture"""
    if _NOW.blur:
        _NOW.blur.stop()

SOLID: Final[set[str]] = {"MESH", "CURVE", "CURVES", "SURFACE", "FONT", "META", "VOLUME", "POINTCLOUD"}

def window() -> int:
    ls = [o for o in scene().objects if o.type in SOLID and not o.hide_viewport]
    for o in ls:
        o.hide_viewport = True
    return len(ls)

def _feeds(nt: bpy.types.ShaderNodeTree) -> Feeds:
    """who feeds a socket (asking the sockets themselves is slow: each time Blender looks through all links)"""
    return {
        item.to_socket.as_pointer(): (item.from_node, item.from_socket)
        for item in nt.links
        if item.to_socket and item.from_node and item.from_socket
    }

def _hangs(x: bpy.types.Node, r: bpy.types.Node, come: Feeds, seen: set[bpy.types.Node]) -> bool:
    """does node x hang on node r?"""
    if x == r:
        return True
    if x in seen:
        return False
    seen.add(x)
    return any(_hangs(come[p][0], r, come, seen) for i in x.inputs if (p := i.as_pointer()) in come)

def _multiplies(n: bpy.types.Node) -> bool:
    return isinstance(n, bpy.types.ShaderNodeMath) and n.operation == "MULTIPLY"

def rays() -> int:
    """Her drawing feels its way with rays (what lies towards the light, behind a contour, under a hem) and passes
    them on through ink and thin things: up to six in a row, all six even when the first has met cloth.
    What the later ones bring is multiplied by "the one before was let through"; with this number in the length of the
    ray it is not sent at all when it cannot count."""
    n = 0
    for nt in _trees():
        rs = [x for x in nt.nodes if x.bl_idname == "ShaderNodeRaycast"]
        if not rs:
            continue
        come = _feeds(nt)
        go: dict[int, list[tuple[bpy.types.Node, bpy.types.NodeSocket]]] = {}  # whom does a socket feed
        for item in nt.links:
            if item.from_socket and item.to_node and item.to_socket:
                go.setdefault(item.from_socket.as_pointer(), []).append((item.to_node, item.to_socket))
        plan: list[tuple[bpy.types.Node, bpy.types.NodeSocket, bpy.types.NodeSocket | None]] = []
        for r in rs:
            o = r.outputs["Is Hit"]
            for _ in range(3):
                ts = go.get(o.as_pointer(), ())
                if len(ts) != 1:
                    break
                t, q = ts[0]
                if not _multiplies(t):
                    break
                x = come.get(t.inputs[1 if t.inputs[0] == q else 0].as_pointer())
                if x and not _hangs(x[0], r, come, set()):
                    far = come.get(r.inputs["Length"].as_pointer())
                    plan.append((r, x[1], far[1] if far else None))
                    break
                o = t.outputs[0]
        for r, gate, length in plan:
            ls = r.inputs["Length"]
            y = setup(nt.nodes.new("ShaderNodeMath"), operation="GREATER_THAN")
            _ = nt.links.new(gate, y.inputs[0])
            put(y.inputs[1], 0.0)
            m = setup(nt.nodes.new("ShaderNodeMath"), operation="MULTIPLY")
            _ = nt.links.new(y.outputs[0], m.inputs[1])
            n += 1
            if length:
                _ = nt.links.new(length, m.inputs[0])
            else:
                put(m.inputs[0], value(ls))
            _ = nt.links.new(m.outputs[0], ls)
    return n

@final
class _Whole(Exception):
    pass

@final
@dataclass(slots=True)
class _Veil:
    """a material that may let light through; top: the shader its short answer was made for"""

    tree: bpy.types.ShaderNodeTree
    out: bpy.types.Node
    top: bpy.types.NodeSocket | None = None

@final
class Shadows:
    """A ray that only asks whether something stands between a point and a lamp needs to know how far a surface lets
    light through, not how it looks. Cycles works out the whole material all the same as soon as any part
    of it may be transparent (the lips of the great waves, the ends of her hair, the ink round her, the stones that
    S16 takes apart). Such materials get a short answer for these rays: the same mixture of what is
    transparent and what is not, without the looks."""

    def __init__(self) -> None:
        self.twins: dict[bpy.types.ShaderNodeTree, bpy.types.ShaderNodeTree] = {}
        self.veils: list[_Veil] = []
        for m in bpy.data.materials:
            nt = m.node_tree
            out = _out(nt) if nt else None
            if nt and out and self.clear(nt) and sum(1 for _ in self.all(nt, set())) >= 14:
                self.veils.append(_Veil(nt, out))
        self.n: int = self.go()

    def go(self) -> int:
        """also before every picture: S16 changes the shader of its stones when the wave starts"""
        n = 0
        for x in self.veils:
            nt = x.tree
            surface = x.out.inputs["Surface"]
            top = source(surface)
            if top is None or top == x.top or (top.node and top.node.label == "LEAN"):
                continue
            x.top = top
            new: list[bpy.types.Node] = []
            try:
                w = self.way(nt, _feeds(nt), surface, new)
            except _Whole:
                w = None
            if w is None:
                for q in new:
                    nt.nodes.remove(q)
                continue
            q = nt.nodes.new("ShaderNodeMixShader")
            q.label = "LEAN"
            lp = nt.nodes.new("ShaderNodeLightPath")
            _ = nt.links.new(lp.outputs["Is Shadow Ray"], q.inputs[0])
            _ = nt.links.new(top, q.inputs[1])
            _ = nt.links.new(w, q.inputs[2])
            _ = nt.links.new(q.outputs[0], surface)
            n += 1
        return n

    def all(self, nt: bpy.types.ShaderNodeTree | None, seen: set[bpy.types.ShaderNodeTree]) -> Iterator[bpy.types.Node]:
        if nt is None or nt in seen:
            return
        seen.add(nt)
        for x in nt.nodes:
            yield x
            if x.type == "GROUP":
                yield from self.all(_inside(x), seen)

    def clear(self, nt: bpy.types.ShaderNodeTree | None) -> bool:
        """may anything in here let light through?"""
        return any(
            x.type in ("BSDF_TRANSPARENT", "HOLDOUT")
            or (x.type == "BSDF_PRINCIPLED" and (x.inputs["Alpha"].is_linked or number(x.inputs["Alpha"]) < 1))
            for x in self.all(nt, set())
        )

    def way(
        self, nt: bpy.types.ShaderNodeTree, come: Feeds, sock: bpy.types.NodeSocket, new: list[bpy.types.Node]
    ) -> bpy.types.NodeSocket | None:
        """what is left of the shader at this socket for such a ray: a socket of the same tree, or None (lets nothing
        through)"""
        x = come.get(sock.as_pointer())
        while x and x[0].type == "REROUTE":
            x = come.get(x[0].inputs[0].as_pointer())
        if not x:
            return None
        k, o = x

        def copy(a: bpy.types.NodeSocket, b: bpy.types.NodeSocket) -> None:
            if hasattr(a, "default_value"):
                put(b, value(a))
            if a.as_pointer() in come:
                _ = nt.links.new(come[a.as_pointer()][1], b)

        def node(kind: str) -> bpy.types.Node:
            new.append(nt.nodes.new(kind))
            return new[-1]

        if k.type == "GROUP_INPUT":
            return o
        if k.type == "BSDF_TRANSPARENT":
            q = node("ShaderNodeBsdfTransparent")
            copy(k.inputs[0], q.inputs[0])
            return q.outputs[0]
        if k.type in ("MIX_SHADER", "ADD_SHADER"):
            ways = [self.way(nt, come, y, new) for y in k.inputs if y.type == "SHADER"]
            if ways == [None, None]:
                return None
            q = node("ShaderNodeMixShader" if k.type == "MIX_SHADER" else "ShaderNodeAddShader")
            if k.type == "MIX_SHADER":
                copy(k.inputs[0], q.inputs[0])
            for a, y in zip(ways, [y for y in q.inputs if y.type == "SHADER"], strict=True):
                if a:
                    _ = nt.links.new(a, y)
            return q.outputs[0]
        if k.type == "GROUP" and (inner := _inside(k)):
            inp = [y for y in k.inputs if y.type == "SHADER" and y.as_pointer() in come]
            if not inp and not self.clear(inner):
                return None
            q = node("ShaderNodeGroup")
            _ = setup(q, node_tree=self.twin(inner))
            for a, b in zip(k.inputs, q.inputs, strict=False):
                if a.type == "CUSTOM":
                    continue
                if a.type == "SHADER":
                    if w := self.way(nt, come, a, new):
                        _ = nt.links.new(w, b)
                else:
                    copy(a, b)
            return next(y for y in q.outputs if y.identifier == o.identifier)
        if k.type in ("HOLDOUT", "SCRIPT") or (
            k.type == "BSDF_PRINCIPLED" and (k.inputs["Alpha"].is_linked or number(k.inputs["Alpha"]) < 1)
        ):
            raise _Whole
        return None

    def twin(self, g: bpy.types.ShaderNodeTree) -> bpy.types.ShaderNodeTree:
        """copy of a shader group that keeps only what is transparent"""
        if g not in self.twins:
            if g.animation_data and (len(g.animation_data.drivers) or g.animation_data.action):
                raise _Whole  # its numbers move: the copy would not follow
            t = exact(g.copy(), bpy.types.ShaderNodeTree)
            t.name = g.name + " short"
            out = next(x for x in t.nodes if isinstance(x, bpy.types.NodeGroupOutput) and x.is_active_output)
            come = _feeds(t)
            for i, w in [(i, self.way(t, come, i, [])) for i in out.inputs if i.type == "SHADER"]:
                for item in [part for part in t.links if part.to_socket == i]:
                    t.links.remove(item)
                if w:
                    _ = t.links.new(w, i)
            self.twins[g] = t
        return self.twins[g]

def world(s: bpy.types.Scene) -> int:
    """a plain gradient does not need a map of 4096 x 2048 places to find its brightest one"""
    w = s.world
    nt = w.node_tree if w else None
    if not w or not nt or world_cycles(w).sampling_method != "AUTOMATIC":
        return 0

    def types(t: bpy.types.ShaderNodeTree, seen: set[bpy.types.ShaderNodeTree]) -> Iterator[str]:
        if t in seen:
            return
        seen.add(t)
        for n in t.nodes:
            yield n.type
            if inner := _inside(n):
                yield from types(inner, seen)

    ts = set(types(nt, set()))
    if ts & {"TEX_IMAGE", "TEX_ENVIRONMENT", "TEX_SKY"}:
        return 0
    world_cycles(w).sampling_method = "MANUAL"
    world_cycles(w).sample_map_resolution = 2048 if any(t.startswith("TEX_") and t != "TEX_COORD" for t in ts) else 1024
    w.update_tag()
    return 1

def twice() -> int:
    """Cycles moves every mesh that is used once to its place in the world itself, point by point with a single
    thread, for a blurred picture three times (.1 to .6 s). A mesh that is used twice stays where it is and
    the card does the move. So her meshes get a second use, a hundred kilometres under the ground and visible to no
    ray that is ever sent."""
    h = her_meshes()
    r = {o.parent for o in h}
    if not h or all(q is None or q.matrix_world == Matrix.Identity(4) for q in r):
        return 0
    c = bpy.data.collections.new("HER_TWICE")
    for o in h:
        c.objects.link(o)
    e = bpy.data.objects.new("HER_TWICE", None)
    scene().collection.objects.link(e)
    e.instance_type = "COLLECTION"
    e.instance_collection = c
    e.location = (0, 0, -1e5)
    e.hide_viewport = True
    e.visible_camera = False
    e.visible_diffuse = False
    e.visible_glossy = False
    e.visible_transmission = False
    e.visible_shadow = False
    e.visible_volume_scatter = True
    return len(h)

def batches(s: bpy.types.Scene, frames: Sequence[int] = ()) -> bool:
    """A picture with haze in it is rendered in portions of 1, 1, 2, 4, 8, 16 ... samples: after each one Cycles
    smooths what it has learned about the haze (Session: limit = next power of two). Every portion ends with a long
    tail in which the card
    waits for the last few rays: 33 samples take 3.1 s in seven portions and 2.2 s in two (S07). The rays are the
    same, only the chance to be scattered by the haze or not is learned from the first sample alone: 52 dB (S07), 55
    dB (S21), depth equal.
    Only for the shots in HAZE; LEAN=+batches: for any shot, to measure it.
    There is no switch for it, so the one short function that sets the limit is changed in the memory of this process
    (not in the file). It is only touched when program, place and every byte are the ones we know; any other Blender
    stays as it is."""
    a, b = HAZE.get(str(s.get("shot")), (1, 0))
    if not (frames and a <= min(frames) and max(frames) <= b) and "+batches" not in _off.split(","):
        return False
    if bpy.app.build_hash != b"6dba84d904e6" or os.name != "nt" or os.path.getsize(bpy.app.binary_path) != 127372248:
        return False  # 5.3.1 for Windows
    k = ctypes.WinDLL("kernel32")
    k.GetModuleHandleW.restype = ctypes.c_void_p
    k.GetModuleHandleW.argtypes = [ctypes.c_wchar_p]
    k.VirtualProtect.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint32)]
    k.VirtualProtect.restype = ctypes.c_int
    at: int = k.GetModuleHandleW(None) + 0x407C880
    was = bytes.fromhex("8b817c06000039d04189d0440f4cc085c0440f44c24489817c060000c3")
    # RenderScheduler::set_limit_samples_per_update(): limit = min(limit, new) -> no limit
    new = bytes.fromhex("c7817c06000000000000c3")
    if ctypes.string_at(at, len(new)) == new:
        return True
    if ctypes.string_at(at, len(was)) != was:
        return False
    old = ctypes.c_uint32()
    if not k.VirtualProtect(at, len(was), 0x40, ctypes.byref(old)):
        return False
    _ = ctypes.memmove(at, new, len(new))
    k.VirtualProtect(at, len(was), old.value, ctypes.byref(old))
    return True

@final
@dataclass(slots=True)
class _Steps:
    """what this process leaves out; name: the step that is being taken, for the message if it fails"""

    light: Light | None = None
    films: Films | None = None
    parts: Parts | None = None
    blur: Blur | None = None
    shadows: Shadows | None = None
    name: str = ""

    def go(self, name: str) -> bool:
        self.name = name
        return on(name)

_NOW: Final[_Steps] = _Steps()

def prepare(s: bpy.types.Scene, frames: Sequence[int] = ()) -> None:
    """once per process, after the scene is built and set to its first frame. If one of the steps meets something it
    cannot digest, Blender starts again without this step: slower, but the picture comes"""
    if s.get("_lean") or str(s.render.engine) != "CYCLES":
        return
    try:
        _prepare(s, frames)
    except Exception:
        step = _NOW.name
        traceback.print_exc()
        say(f'LEAN: step "{step}" failed, starting again without it (please tell PERF)')
        if os.environ.get("LEAN_STRICT") or not step or not on(step):
            raise
        os._exit(
            subprocess.run(
                [bpy.app.binary_path, *sys.argv[1:]],
                env={**os.environ, "LEAN": (_off + "," if _off else "") + "-" + step},
                check=False,
            ).returncode
        )

def _prepare(s: bpy.types.Scene, frames: Sequence[int]) -> None:
    s["_lean"] = 1
    t = time.time()
    now = _NOW
    now.light = now.films = now.parts = now.blur = now.shadows = None
    told: list[str] = []
    fs = sorted(set(range(s.frame_start, s.frame_end + 1)) | set(frames))
    if now.go("parts") and (parts := Parts()).parts:
        now.parts = parts
        told.append(f"{len(parts.parts)} big meshes in {sum(map(len, parts.parts))} parts")
    if now.go("lights"):
        told.append(f"{lights()} glowing surfaces are no lamps")
    if now.go("clock"):
        told.append(f"{clock()} clocks")
    if now.go("still"):
        told.append(f"{still(fs)} numbers that never move")
    if now.go("rays") and (k := rays()):
        told.append(f"{k} rays only when they count")
    if now.go("shadows") and (shadows := Shadows()).veils:
        now.shadows = shadows
        told.append(f"{shadows.n} short answers for shadow rays")
    if now.go("films") and (films := Films()).films:
        now.films = films
        told.append(f"{len(films.films)} image sequences")
    if now.go("light") and (light := Light(fs)).users:
        now.light = light
        left = f"; not understood: {', '.join(light.left)}" if light.left else ""
        told.append(f"{len(light.ch)} that do, for {len(light.users)} objects ({light.n} places{left})")
    if now.go("world") and world(s):
        told.append("small map of the sky")
    if now.go("blur") and her_meshes():
        now.blur = Blur()
    if now.go("twice") and scene_cycles(s).volume_bounces == 0 and (k := twice()):
        told.append(f"{k} of her meshes stay in place")
    if now.go("batches") and batches(s, frames):
        told.append("haze in one portion")
    if now.go("window"):
        told.append(f"{window()} objects out of the window")
    now.name = ""
    say("LEAN", "; ".join(told) or "off", f"({time.time() - t:.1f}s)")
