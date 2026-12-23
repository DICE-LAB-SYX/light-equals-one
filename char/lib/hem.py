from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Final, NamedTuple, Protocol, cast

from char.lib import dyn, skirt24, toon
from common.bl import (
    Setting,
    exact,
    feed,
    fill,
    find,
    geometry_group,
    layer,
    layer_of,
    mesh,
    modifier,
    nodes_modifier,
    plug,
    put,
    read,
    scene,
    setup,
    skeleton,
)
from common.kinds import F64, Ints, Vec, xyz
from common.say import say

import bpy
import numpy as np

# (frame, value)
type Keys = Sequence[tuple[float, float]]

FLOAT: Final[str] = "NodeSocketFloat"
GEOMETRY: Final[str] = "NodeSocketGeometry"
OBJECT: Final[str] = "NodeSocketObject"

class Pile(NamedTuple):
    """How a sheet lies: metres over the petticoat's mean surface, what is left of the depth of its pleats and gathers,
    its lowest height over the floor."""

    over: float
    keep: float
    low: float

PILE: Final[dict[str, Pile]] = {
    "sk_under": Pile(-0.0030, 0.05, 0.0008),
    "sk_flounce": Pile(0.0, 0.34, 0.0016),
    "sk_seamcord": Pile(0.0006, 0.34, 0.0020),
    "sk_front": Pile(0.0048, 0.24, 0.0036),
    "sk_orange": Pile(0.0135, 0.30, 0.0070),
    "sk_blackL": Pile(0.0056, 0.24, 0.0040),
    "sk_blackR": Pile(0.0056, 0.24, 0.0040),
    "sk_overL": Pile(0.0105, 0.30, 0.0060),
    "sk_overR": Pile(0.0105, 0.30, 0.0060),
    "sk_overB": Pile(0.0105, 0.30, 0.0060),
    "sk_bandL": Pile(0.0115, 0.30, 0.0066),
    "sk_bandR": Pile(0.0115, 0.30, 0.0066),
}

def _low(t: F64, q: F64, pc: int) -> F64:
    """the innermost fold of a sheet along the rib (t: 0 waist .. 1 hem)"""
    c = np.linspace(0.3, 1.1, 33)
    v = np.full(33, np.nan)
    for i, x in enumerate(c):
        m = np.abs(t - x) < 0.035
        if m.sum() > 12:
            v[i] = np.percentile(q[m], pc)
    ok = ~np.isnan(v)
    return np.interp(t, c[ok], v[ok])

def _ribs(rig: bpy.types.Object) -> Callable[[F64, F64], F64]:
    """how far the ribs of the skirt stand from its base surface: function (angle, 0 waist .. 1 hem) -> metres. On the
    floor it is the ribs that lie, all at one height, whatever the distance of the sheets from them is on that side"""
    from char.modules import skirt

    bs = skeleton(rig).bones
    ts = np.linspace(0.4, 1.05, 14)
    found: list[tuple[float, F64]] = []
    for i in range(64):
        n = [b.name for b in bs if b.name.startswith(f"skirt#{i:02d}.")]
        if not n:
            break
        n.sort()
        xs = np.array([*(xyz(bs[k].head_local) for k in n), xyz(bs[n[-1]].tail_local)])
        ph, q = skirt24.place(xs)
        t = skirt.rib_s(ph, xs[:, 2])
        a = float(np.arctan2(np.sin(ph[len(ph) // 2 :]).mean(), np.cos(ph[len(ph) // 2 :]).mean()))
        found.append((a, np.interp(ts, t, q)))
    turn = np.array([a for a, _ in found])
    o = np.argsort(turn)
    turn = turn[o]
    qs = np.array([q for _, q in found])[o]
    turn = np.r_[turn[-1] - 2 * np.pi, turn, turn[0] + 2 * np.pi]
    qs = np.vstack([qs[-1:], qs, qs[:1]])

    def f(ph: F64, t: F64) -> F64:
        j = np.clip(np.searchsorted(turn, ph) - 1, 0, len(turn) - 2)
        u = (ph - turn[j]) / (turn[j + 1] - turn[j])
        x = np.clip((t - ts[0]) / (ts[1] - ts[0]), 0, len(ts) - 1.001)
        k = x.astype(int)
        v = x - k

        def g(m: Ints) -> F64:
            return qs[m, k] * (1 - v) + qs[m, k + 1] * v

        return g(j) * (1 - u) + g(j + 1) * u

    return f

def _facing(o: bpy.types.Object) -> F64:
    """1 for the points of the facing sewn to the inner side of a sheet (materials sk_ivory_in...): pressed together
    with the pleats it would show through the cloth"""
    me = mesh(o)
    n = np.zeros(len(me.vertices))
    ix = [i for i, m in enumerate(me.materials) if m and "_in_" in m.name + "_"]
    if not ix:
        return n
    a = np.empty(len(me.polygons), np.int32)
    read(me.polygons, "material_index", a)
    b = np.empty(len(me.polygons), np.int32)
    read(me.polygons, "loop_total", b)
    ls = np.empty(len(me.loops), np.int32)
    read(me.loops, "vertex_index", ls)
    f = np.repeat(np.isin(a, ix), b)
    n[ls[f]] = 1.0
    n[ls[~f]] = 0.0
    return n

def _rig(o: bpy.types.Object) -> bpy.types.ArmatureModifier | None:
    return next((m for m in o.modifiers if isinstance(m, bpy.types.ArmatureModifier)), None)

def _bones(o: bpy.types.Object) -> bpy.types.Object:
    """the armature that moves an object"""
    if (m := _rig(o)) is None or m.object is None:
        raise ValueError(f"{o.name} hangs on no bones")
    return m.object

def _after(o: bpy.types.Object, test: Callable[[bpy.types.Modifier], bool]) -> int:
    """the place behind a modifier, 0 when there is none like that"""
    return next((k for k, x in enumerate(o.modifiers) if test(x)), -1) + 1

class _Dial(Protocol):
    value: Setting

    def keyframe_insert(self, data_path: str, *, frame: float) -> bool: ...

def _work(
    o: bpy.types.Object, group: bpy.types.NodeTree, name: str, at: int, keys: Keys | None, **given: Setting
) -> None:
    """Let a group of geometry nodes work on an object, as modifier number `at`. keys: of its input `On`, given: its
    other inputs."""
    old = find(o.modifiers, name)
    m = exact(old, bpy.types.NodesModifier) if old else nodes_modifier(o, group, name)
    m.node_group = group
    ids = {
        i.name: i.identifier
        for i in group.interface.items_tree
        if isinstance(i, bpy.types.NodeTreeInterfaceSocket) and i.in_out == "INPUT"
    }
    for n, v in given.items():
        feed(m, ids[n], v)
    on = cast(_Dial, getattr(getattr(m.properties, "inputs"), ids["On"]))
    on.value = 1.0
    o.modifiers.move(list(o.modifiers).index(m), at)
    for f, v in keys or ():
        on.value = v
        _ = on.keyframe_insert("value", frame=f)

def floor_group() -> bpy.types.NodeTree:
    """geometry nodes: no point lower than `Low` over the floor `Z`; a soft corner, so that a wave runs out flat
    instead of being cut"""
    if old := find(bpy.data.node_groups, "HemFloor"):
        return old
    g = geometry_group("HemFloor")
    _ = plug(g, "Geometry", GEOMETRY)
    _ = plug(g, "Geometry", GEOMETRY, "OUTPUT")
    for n, v in (("Low", 0.002), ("Z", 0.0), ("On", 1.0)):
        _ = setup(plug(g, n, FLOAT), default_value=v)
    b = toon.Builder(g)
    gi, go, sp = b.n("NodeGroupInput"), b.n("NodeGroupOutput"), b.n("GeometryNodeSetPosition")
    po = b.n("GeometryNodeInputPosition")
    xy = b.n("ShaderNodeSeparateXYZ")
    b.link(po.outputs[0], xy.inputs[0])
    lo = b.math("ADD", gi.outputs["Low"], gi.outputs["Z"])
    up = b.math("SMOOTH_MAX", xy.outputs[2], lo, 0.0040)
    dz = b.math("MULTIPLY", b.math("SUBTRACT", up, xy.outputs[2]), gi.outputs["On"])
    of = b.n("ShaderNodeCombineXYZ")
    b.link(dz, of.inputs[2])
    b.link(gi.outputs["Geometry"], sp.inputs["Geometry"])
    b.link(of.outputs[0], sp.inputs["Offset"])
    b.link(sp.outputs[0], go.inputs["Geometry"])
    return g

def on_floor(o: bpy.types.Object, low: float, z: float = 0.0, keys: Keys | None = None) -> None:
    """the modifier for one object, between its armature and everything that follows"""
    _work(o, floor_group(), "Floor", _after(o, lambda m: m.type == "ARMATURE"), keys, Low=float(low), Z=float(z))

def solid(n: str) -> bpy.types.Object | None:
    """the boot without its ink hull (whose faces look inwards), only moved by the bones: what the cloth is measured
    against. It shares the mesh, so the weights are there already"""
    if old := find(bpy.data.objects, n + "_solid"):
        return old
    if (o := find(bpy.data.objects, n)) is None:
        return None
    q = bpy.data.objects.new(n + "_solid", o.data)
    scene().collection.objects.link(q)
    q.parent = o.parent
    q.matrix_parent_inverse = o.matrix_parent_inverse.copy()
    q.matrix_basis = o.matrix_basis.copy()
    if a := _rig(o):
        m = modifier(q, "Armature", "ARMATURE")
        _ = setup(m, object=a.object, use_deform_preserve_volume=a.use_deform_preserve_volume)
    q.hide_render = True
    return q

def boot_group() -> bpy.types.NodeTree:
    """geometry nodes: a point inside the boot, or closer than `Gap` to it, goes straight out, to a distance between
    `Low` and `Gap`: what was further out stays further out, so that the gathers keep their order. Only within `Reach`
    of its surface, so that nothing far away is judged"""
    if old := find(bpy.data.node_groups, "HemBoot"):
        return old
    g = geometry_group("HemBoot")
    _ = plug(g, "Geometry", GEOMETRY)
    _ = plug(g, "Geometry", GEOMETRY, "OUTPUT")
    _ = plug(g, "Boot", OBJECT)
    for n, d in (("Low", 0.0015), ("Gap", 0.0045), ("Reach", 0.05), ("On", 1.0)):
        _ = setup(plug(g, n, FLOAT), default_value=d)
    b = toon.Builder(g)
    m = b.math
    gi, go = b.n("NodeGroupInput").outputs, b.n("NodeGroupOutput")
    oi = b.n("GeometryNodeObjectInfo", transform_space="RELATIVE")
    b.link(gi["Boot"], oi.inputs["Object"])
    po = b.n("GeometryNodeInputPosition")
    pr = b.n("GeometryNodeProximity", target_element="FACES")
    b.link(oi.outputs["Geometry"], next(i for i in pr.inputs if i.type == "GEOMETRY"))
    b.link(po.outputs[0], pr.inputs["Sample Position" if "Sample Position" in pr.inputs else "Source Position"])
    sn = b.n("GeometryNodeSampleNearestSurface", data_type="FLOAT_VECTOR")
    b.link(oi.outputs["Geometry"], sn.inputs["Mesh"])
    no = b.n("GeometryNodeInputNormal")
    b.link(no.outputs[0], next(i for i in sn.inputs if i.type == "VECTOR" and i.name == "Value" and i.enabled))
    b.link(po.outputs[0], sn.inputs["Sample Position"])
    nv = next(o for o in sn.outputs if o.type == "VECTOR" and o.enabled)
    sd = b.vector_math("DOT_PRODUCT", b.vector_math("SUBTRACT", po.outputs[0], pr.outputs["Position"]), nv, out=1)
    rg = m("SUBTRACT", gi["Gap"], gi["Low"])
    fade = m("EXPONENT", m("MINIMUM", m("DIVIDE", m("SUBTRACT", sd, gi["Gap"]), rg), 0.0), 0.0)
    to = m("ADD", gi["Low"], m("MULTIPLY", rg, fade))
    e = m("MULTIPLY", m("SUBTRACT", to, sd), m("LESS_THAN", sd, gi["Gap"]))
    e = m("MULTIPLY", m("MULTIPLY", e, m("LESS_THAN", pr.outputs["Distance"], gi["Reach"])), gi["On"])
    sp = b.n("GeometryNodeSetPosition")
    b.link(gi["Geometry"], sp.inputs["Geometry"])
    b.link(b.vector_math("SCALE", nv, k=e), sp.inputs["Offset"])
    b.link(sp.outputs[0], go.inputs["Geometry"])
    return g

def off_boot(
    o: bpy.types.Object, boots: Sequence[str], gap: tuple[float, float] = (0.0015, 0.0045), keys: Keys | None = None
) -> None:
    """a hem that hangs over the front foot lies on the toe instead of letting it through"""
    at = _after(o, lambda m: m.name == "Floor")
    g = boot_group()
    for n in boots:
        if t := solid(n):
            _work(o, g, "Boot_" + n, at, keys, Boot=t, Low=float(gap[0]), Gap=float(gap[1]))
            at += 1

def bump_group() -> bpy.types.NodeTree:
    """geometry nodes: over the toe the front sheet is lifted as a whole, by a smooth hill of `Height` round `Toe`:
    pushed out point by point its pleats and its two sides would change places"""
    if old := find(bpy.data.node_groups, "HemBump"):
        return old
    g = geometry_group("HemBump")
    _ = plug(g, "Geometry", GEOMETRY)
    _ = plug(g, "Geometry", GEOMETRY, "OUTPUT")
    _ = plug(g, "Toe", OBJECT)
    for n, d in (("Height", 0.018), ("Radius", 0.15), ("On", 1.0)):
        _ = setup(plug(g, n, FLOAT), default_value=d)
    b = toon.Builder(g)
    gi, go = b.n("NodeGroupInput").outputs, b.n("NodeGroupOutput")
    oi = b.n("GeometryNodeObjectInfo", transform_space="RELATIVE")
    b.link(gi["Toe"], oi.inputs["Object"])
    po = b.n("GeometryNodeInputPosition")
    c = oi.outputs["Location"]
    ds = b.vector_math("DISTANCE", po.outputs[0], c, out=1)
    mr = b.n("ShaderNodeMapRange", interpolation_type="SMOOTHERSTEP")
    b.link(ds, mr.inputs["Value"])
    put(mr.inputs["From Min"], 0.02)
    b.link(gi["Radius"], mr.inputs["From Max"])
    b.link(gi["Height"], mr.inputs["To Min"])
    put(mr.inputs["To Max"], 0.0)
    k = b.math("MULTIPLY", mr.outputs["Result"], gi["On"])
    d = b.vector_math("NORMALIZE", b.vector_math("SUBTRACT", po.outputs[0], b.vector_math("ADD", c, (0.0, 0.0, -0.10))))
    sp = b.n("GeometryNodeSetPosition")
    b.link(gi["Geometry"], sp.inputs["Geometry"])
    b.link(b.vector_math("SCALE", d, k=k), sp.inputs["Offset"])
    b.link(sp.outputs[0], go.inputs["Geometry"])
    return g

def _empty(name: str, rig: bpy.types.Object, bone: str) -> bpy.types.Object:
    """an empty at the tip of a bone"""
    t = bpy.data.objects.new(name, None)
    scene().collection.objects.link(t)
    t.parent = rig
    t.parent_type = "BONE"
    t.parent_bone = bone
    t.hide_render = True
    return t

def over_toe(o: bpy.types.Object, boots: Sequence[str], height: float = 0.007, keys: Keys | None = None) -> None:
    rig = _bones(o)
    g = bump_group()
    at = _after(o, lambda m: m.name == "Floor")
    for n in boots:
        b = "toe." + n[-1]
        if b not in skeleton(rig).bones:
            continue
        t = find(bpy.data.objects, "HEM_" + b) or _empty("HEM_" + b, rig, b)
        _work(o, g, "Toe_" + n, at, keys, Toe=t, Height=float(height))
        at += 1

def drape_group() -> bpy.types.NodeTree:
    """geometry nodes: the edge of the ruffle goes round a shoe that stands on the floor and touches the floor there,
    so that no sole looks out under it. Each point follows as far as it is down the ruffle (attribute hem_v: 0 at the
    seam .. 1 at the edge);
    the ruffle between lies on the toe (HemBoot). The outline of the sole, seen from above, is a capsule 84 mm wide
    behind `Tip`"""
    if old := find(bpy.data.node_groups, "HemDrape"):
        return old
    g = geometry_group("HemDrape")
    _ = plug(g, "Geometry", GEOMETRY)
    _ = plug(g, "Geometry", GEOMETRY, "OUTPUT")
    _ = plug(g, "Tip", OBJECT)
    for n, d in (("Clear", 0.016), ("Z", 0.0), ("On", 1.0)):
        _ = setup(plug(g, n, FLOAT), default_value=d)
    b = toon.Builder(g)
    m, v = b.math, b.vector_math
    gi, go = b.n("NodeGroupInput").outputs, b.n("NodeGroupOutput")
    oi = b.n("GeometryNodeObjectInfo", transform_space="RELATIVE")
    b.link(gi["Tip"], oi.inputs["Object"])
    po = b.n("GeometryNodeInputPosition")
    at = b.n("GeometryNodeInputNamedAttribute", data_type="FLOAT")
    put(at.inputs["Name"], "hem_v")
    hv = next(o for o in at.outputs if o.type == "VALUE" and o.enabled)
    ro = b.n("FunctionNodeRotateVector")
    put(ro.inputs["Vector"], (0.0, 1.0, 0.0))
    b.link(oi.outputs["Rotation"], ro.inputs["Rotation"])
    fw = v("NORMALIZE", v("MULTIPLY", ro.outputs[0], (1.0, 1.0, 0.0)))
    e = v("MULTIPLY", v("SUBTRACT", po.outputs[0], oi.outputs["Location"]), (1.0, 1.0, 0.0))
    a = v("DOT_PRODUCT", e, fw, out=1)
    height = b.sep(po.outputs[0])[2]
    z = m("SUBTRACT", height, gi["Z"])
    ac = m("MINIMUM", m("MAXIMUM", a, -0.20), -0.042)
    r = v("SUBTRACT", e, v("SCALE", fw, k=ac))
    ln = v("LENGTH", r, out=1)
    d = m("SUBTRACT", ln, 0.042)  # distance from the outline of the sole
    k = m("MULTIPLY", m("MULTIPLY", b.ramp(d, 0.05, 0.15, 1.0, 0.0), b.ramp(a, -0.16, -0.08)), gi["On"])
    out = m("MULTIPLY", m("MAXIMUM", m("SUBTRACT", gi["Clear"], d), 0.0), m("MULTIPLY", b.ramp(hv, 0.35, 0.90), k))
    dz = m("MULTIPLY", m("MINIMUM", m("SUBTRACT", 0.0030, z), 0.0), m("MULTIPLY", b.ramp(hv, 0.0, 1.0), k))
    up = b.n("ShaderNodeCombineXYZ")
    b.link(dz, up.inputs[2])
    sp = b.n("GeometryNodeSetPosition")
    b.link(gi["Geometry"], sp.inputs["Geometry"])
    b.link(v("ADD", v("SCALE", v("NORMALIZE", r), k=out), up.outputs[0]), sp.inputs["Offset"])
    b.link(sp.outputs[0], go.inputs["Geometry"])
    return g

def _down(o: bpy.types.Object, t: F64, lo: float, hi: float) -> None:
    """hem_v: how far down the ruffle a point is, for the lining behind it as well: both follow in the same way"""
    me = mesh(o)
    a = layer_of(me, "hem_v") if "hem_v" in me.attributes else layer(me, "hem_v", "FLOAT", "POINT")
    fill(a.data, "value", np.clip((t - lo) / (hi - lo), 0, 1).astype(np.float32))

def _tip(rig: bpy.types.Object, sd: str) -> bpy.types.Object | None:
    """an empty at the tip of the shoe, looking forwards (its y axis), carried by the toe bone"""
    b = "toe." + sd
    if t := find(bpy.data.objects, "HEM_tip." + sd):
        return t
    if (bone := find(skeleton(rig).bones, b)) is None:
        return None
    y: F64 = np.array(bone.matrix_local)[:3, 1]
    if (o := find(bpy.data.objects, "sk_sole" + sd) or find(bpy.data.objects, "sk_boot" + sd)) is None:
        return None
    ps = np.empty(len(mesh(o).vertices) * 3, np.float32)
    read(mesh(o).vertices, "co", ps)
    d = float(((ps.reshape(-1, 3) - np.array(bone.tail_local)) @ y).max())
    t = _empty("HEM_tip." + sd, rig, b)
    t.location = (0, d, 0)
    return t

def drape(o: bpy.types.Object, boots: Sequence[str], z: float = 0.0, keys: Keys | None = None) -> None:
    g = drape_group()
    rig = _bones(o)
    for n in boots:
        if t := _tip(rig, n[-1]):
            _work(o, g, "Drape_" + n, _after(o, lambda m: m.type == "ARMATURE"), keys, Tip=t, Z=float(z))

def lie(
    press: list[tuple[int, float]],
    floor: float = 0.0,
    a: float = 0.50,
    b: float = 0.76,
    also: tuple[str, ...] = (),
    boots: tuple[str, ...] = (),
    cover: tuple[int, int] | None = None,
    rest: float = 0.032,
) -> None:
    """press: [(frame, 0 hangs .. 1 lies)] ; a, b: height on the skirt (0 waist .. 1 hem) from which and to which it
    takes hold ; also: names (beginnings) of other objects that must not go through the floor, hair for instance ;
    boots: objects the petticoat lies on, ('sk_bootL',) for the front foot ; cover: (first, last frame) in which the
    ruffle comes down over the tip of that shoe ; rest: height at which dyn.bake lets the ribs lie (its floor= plus
    the 20 mm radius of a rib)"""
    # (of the lining only the edge comes up behind the ruffle: further up it stays well inside, or it shows where the
    # skirt bends sharply on to the floor)
    from char.modules import skirt

    rib: Callable[[F64, F64], F64] | None = None
    on = [(press[0][0] - 1, 0.0), (press[0][0], 1.0)]
    end = [(press[-1][0] - 1, 1.0), (press[-1][0], 0.0)] if press[-1][1] == 0.0 else []
    on += end
    sheets = 0
    for nm, how in PILE.items():
        if (o := find(bpy.data.objects, nm)) is None:
            continue
        sheets += 1
        rib = rib or _ribs(_bones(o))
        p, ph, q = skirt24.rest(o)
        t = np.clip(skirt.rib_s(ph, p[:, 2]), 0, 1.1)
        w = skirt24.ss(0.86, 0.94, t) if nm == "sk_under" else skirt24.ss(a, b, t)
        ref = rib(ph, t) - rest + floor + 0.0045
        q0 = q - 0.060 * skirt24.ss(0.36, 0.55, t) * (1 - skirt24.ss(0.87, 0.94, t)) if nm == "sk_under" else q
        lying = ref + how.over + how.keep * (q - _low(t, q, 8)) - 0.0018 * _facing(o)
        qs, _ = skirt.body(ph, p[:, 2], 0.0, q0 * (1 - w) + lying * w)
        skirt24.pressed(o, "FLOOR", qs, press)
        # while the cloth comes down the lining may dip into the floor: there nobody sees its edge
        late = [(max(press[0][0], press[1][0] - 1), 0.0), (press[1][0], 1.0), *end]
        on_floor(o, how.low, floor, late if nm == "sk_under" else on)
        # the petticoat lies on the boot, the front sheet is lifted a little there, and the edge of the ruffle goes
        # round the shoe
        if boots and nm in ("sk_under", "sk_flounce", "sk_seamcord", "sk_front"):
            if nm != "sk_front":
                off_boot(
                    o=o,
                    boots=[*boots, *(b.replace("boot", "sole") for b in boots)],
                    gap=(0.0005, 0.0015) if nm == "sk_under" else (0.0015, 0.0045),
                    keys=on,
                )
            else:
                over_toe(o, boots, keys=on)
            if nm in ("sk_flounce", "sk_under") and (ruffle := find(bpy.data.objects, "sk_flounce")):
                xs, x, _ = skirt24.rest(ruffle)
                c0, c1 = cover or (press[0][0] + 2, press[1][0])
                lo, hi = np.percentile(skirt.rib_s(x, xs[:, 2]), (1, 99))
                _down(o, t, float(lo), float(hi))
                drape(o, boots, floor, [(c0, 0.0), (c1, 1.0), *end])
            # the floor has the last word
            behind = (k for k, x in enumerate(o.modifiers) if x.type in ("SUBSURF", "SOLIDIFY"))
            o.modifiers.move(list(o.modifiers).index(o.modifiers["Floor"]), next(behind, len(o.modifiers)) - 1)
    n = 0
    for o in bpy.data.objects:
        if o.type == "MESH" and also and o.name.startswith(also) and _rig(o):
            on_floor(o, 0.0040, floor, on)
            n += 1
    say("HEM lies on the floor:", sheets, "sheets", n, "others")

class Stop(NamedTuple):
    """A light on the floor: the hem ends before `at`, in a lane of this half width that runs towards `to`."""

    at: Vec
    to: Vec
    width: float = 0.05

# how far the hem lies from her, by direction (degrees from her front, + to her left)
REACH: Final[tuple[tuple[float, float], ...]] = ((-110, 0.72), (-90, 0.70), (-60, 0.63), (-30, 0.55), (0, 0.52))

def spread(
    rise: tuple[float, float],
    fall: tuple[float, float] = (1e8, 1e8 + 1),
    stop: Stop | None = None,
    base: dyn.Drawn | None = None,
    pull: float = 380.0,
    az: tuple[float, float, float, float] = (-122.0, -98.0, -16.0, 2.0),
    reach: Sequence[tuple[float, float]] = REACH,
) -> dyn.Drawn:
    """a drawn course for the side of the skirt that lies free on the floor, for dyn.Cloth(shape=...): from the waist
    steeply down, then flat outwards, the hem always pointing away from her. Without it cloth that comes down where it
    must not lie is pushed back by its edge and folds under.
    rise, fall: (first, last frame) of coming and going ; base: another drawn shape that is added (the lap over a raised
    knee) ; az: degrees from her front, + to her left, from which to which it holds"""
    p = np.zeros(2) if stop is None else np.array([stop.at[0], stop.at[1]], float)
    d_ = np.array([1.0, 0.0]) if stop is None else np.array([stop.to[0], stop.to[1]], float) - p
    d_ /= np.linalg.norm(d_)
    sd = np.array([-d_[1], d_[0]])
    wd = 0.05 if stop is None else stop.width

    def ez(f: float, a: float, b: float) -> float:
        u = max(0.0, min(1.0, (f - a) / (b - a)))
        return u * u * (3 - 2 * u)

    def shape(f: float, gs: F64, s: dyn.Sim, arr: F64, bs: F64) -> tuple[F64, F64] | None:
        o = base(f, gs, s, arr, bs) if base else None
        k = ez(f, *rise) * (1 - ez(f, *fall))
        if k <= 0:
            return o
        y, ws = (o[0].copy(), o[1].copy()) if o else (gs.copy(), np.zeros(gs.shape[:2]))
        nm = [q.name for q in s.cols]
        i, j = nm.index("thigh.L"), nm.index("thigh.R")
        left: F64 = (arr[i] - arr[j]) * [1, 1, 0]
        left = left / np.linalg.norm(left)
        fw = np.array([left[1], -left[0], 0.0])
        m: F64 = 0.5 * (arr[i] + arr[j]) * [1, 1, 0]
        for c in s.fl:
            a = float(s.az[c])
            v = k * (dyn.ramp((a - az[0]) / (az[1] - az[0])) * dyn.ramp((az[3] - a) / (az[3] - az[2])))
            if v <= 0:
                continue
            r = np.radians(a)
            d = left * np.sin(r) + fw * np.cos(r)
            rs = float(np.interp(a, [q[0] for q in reach], [q[1] for q in reach]))
            e: F64 = m + d * rs
            aside = abs(float((e[:2] - p) @ sd))
            if stop:
                rs -= (
                    max(float((e[:2] - p) @ d_), 0.0)
                    * (dyn.ramp((2.3 * wd - aside) / (1.3 * wd)))
                    / max(float(d[:2] @ d_), 0.35)
                )
            n = int(s.num[c])
            ls = float(s.arc[n - 1, c])
            g: F64 = gs[0, c]
            r0 = float((g - m) @ d)
            h = max(float(g[2]) - 0.02, 0.05)
            ds = max(rs - r0, 0.05)
            lf = np.clip((ls * ls - h * h - ds * ds) / (2 * max(ls - ds, 0.05)), 0.06, ds + 0.02)
            foot = m + d * (rs - lf)
            foot[2] = 0.03
            hem = m + d * rs
            hem[2] = 0.014
            q = np.array([g, foot, hem, hem + d * 0.3])
            t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
            xs = np.stack([np.interp(s.arc[:, c], t, q[:, x]) for x in range(3)], 1)
            w = (
                pull
                * v
                * (1 + (0.8 * (dyn.ramp((3.0 * wd - aside) / (2.0 * wd))) if stop else 0.0))
                * np.clip((s.arc[:, c] - 0.10) / 0.35, 0, 1)
            )
            ts = ws[:, c] + w
            ok = ts > 0
            y[ok, c] = (y[ok, c] * ws[ok, c][:, None] + xs[ok] * w[ok][:, None]) / ts[ok][:, None]
            ws[:, c] = ts
        if stop:  # nor does what the other shape draws
            q = y[..., :2] - p
            e = np.maximum(q @ d_, 0.0) * dyn.smooth((2.3 * wd - np.abs(q @ sd)) / (1.3 * wd)) * (ws > 0) * k
            y[..., :2] -= e[..., None] * d_
        return y, ws

    return shape
