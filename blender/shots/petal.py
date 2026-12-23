from __future__ import annotations

from collections.abc import Callable
import math
from typing import TYPE_CHECKING, Final

from blender.shots import flora
from common import bl
from common.bl import put, scene, tree
from common.kinds import F64, Floats, Point
from common.paths import ROOT

import numpy as np

if TYPE_CHECKING:
    from blender.shots.ndsl import Num, X

    import bpy
    from mathutils import Quaternion, Vector

R: Final[str] = ROOT
# length and width in metres
LEN: Final[float] = 0.0285
WID: Final[float] = 0.0118

def shape(u: F64, v: F64) -> tuple[F64, F64, F64]:
    """u across -1..1, v along 0 root .. 1 tip -> x,y,z in metres (upper side). A shallow boat: it rests on its belly,
    tip and flanks stand up a little"""
    v_ = np.clip(v, 0, 1)
    w = (
        WID
        / 2
        * (0.17 + 0.83 * np.sin(np.pi * 0.5 * np.clip(v_ / 0.62, 0, 1)) ** 1.15)
        * np.clip(v_ / 0.035, 0, 1) ** 0.5
        * np.sqrt(np.clip(1 - np.clip((v_ - 0.62) / 0.385, 0, 1) ** 2.35, 0, 1))
    )
    w = np.maximum(w, 0.00025)
    notch = 1 - 0.022 * np.exp(-((u / 0.30) ** 2)) * np.clip((v_ - 0.80) / 0.20, 0, 1) ** 2
    bow = 0.0012 * np.sin(np.pi * v_) * 1.0
    x = u * w + bow
    y = (v_ * notch - 0.5) * LEN
    z = (
        0.0021 * np.abs(u) ** 2.2 * (w / (WID / 2))
        + 0.0034 * np.clip((v_ - 0.55) / 0.45, 0, 1) ** 2.2
        + 0.0016 * np.clip((0.40 - v_) / 0.40, 0, 1) ** 2
        - 0.00042 * np.exp(-((u / 0.17) ** 2)) * (1 - 0.6 * v_) * np.clip(v_ / 0.2, 0, 1)
        + 0.00030 * np.cos(u * 7.5) * np.sin(np.pi * v_) * (np.abs(u) < 0.95)
        + 0.0011 * u * (v_ - 0.35)
    )
    return x, y, z

def _relief(us: F64, vs: F64) -> Floats:
    """the furrows and swellings of the tissue at the points of the mesh, about -1..1; the finest part is left to the
    bump map"""
    import OpenEXR
    from scipy.ndimage import gaussian_filter as gf, map_coordinates as mc

    h = np.asarray(OpenEXR.File(flora.tissue("hero"), separate_channels=True).channels()["A"].pixels, "f4")[::4, ::4]
    h = gf(h, (5, 2.2))
    hs, w = h.shape
    h = (h - gf(h, (60, 60))) * 4.0
    return mc(h, [(1 - vs) * (hs - 1), (us * 0.5 + 0.5) * (w - 1)], order=1, mode="nearest")

def mesh(unit: float = 1.0, nu: int = 121, nv: int = 241, name: str = "petal") -> bpy.types.Mesh:
    """one sheet, a quarter of a millimetre in life: real furrows, a rim that rolls up a little and never evenly.
    Attributes: petal (1), pu, pv, _shell (the shadow rays of the drawing pass: the shade under it is made here, see
    shade_palm)"""
    import bpy

    u = np.linspace(-1, 1, nu)
    u = np.sign(u) * (1 - (1 - np.abs(u)) ** 1.18)
    v = np.linspace(0, 1, nv) ** 0.94
    us, vs = np.meshgrid(u, v)
    x, y, z = shape(us, vs)
    es = np.abs(us)
    live = np.clip(vs / 0.10, 0, 1) * np.clip((1 - vs) / 0.06, 0, 1) ** 0.5

    def wob(p: F64) -> F64:
        return 0.50 * np.sin(vs * 17 + p) + 0.32 * np.sin(vs * 31 + 2.1 * p) + 0.18 * np.sin(vs * 53 + 0.7 * p)

    sd = np.where(us < 0, 1.3, 4.0)
    rim = np.clip((es - 0.74) / 0.26, 0, 1) ** 2
    z = (
        z
        + 0.00030 * _relief(us, vs) * live
        + rim * (0.00042 + 0.00034 * wob(sd)) * live * (1 - 0.5 * vs)
        - rim**3 * 0.00022 * live
    )
    # a small nick on one side
    x = x * (1 - 0.012 * rim * (1 + wob(sd + 1.0)) * live) - 0.00016 * np.where(us > 0, 1, 0) * np.exp(
        -(((vs - 0.70) / 0.011) ** 2)
    ) * np.clip((es - 0.93) / 0.07, 0, 1)
    n = nu * nv
    j, i = np.meshgrid(np.arange(nv - 1), np.arange(nu - 1), indexing="ij")
    a = (j * nu + i).ravel()
    fs = np.stack([a, a + 1, a + nu + 1, a + nu], 1)
    me = bpy.data.meshes.new(name)
    me.vertices.add(n)
    bl.fill(me.vertices, "co", (np.stack([x, y, z], -1) * unit).astype("f4").ravel())
    me.loops.add(len(fs) * 4)
    bl.fill(me.loops, "vertex_index", fs.astype("i4").ravel())
    me.polygons.add(len(fs))
    bl.fill(me.polygons, "loop_start", np.arange(0, len(fs) * 4, 4, dtype="i4"))
    bl.fill(me.polygons, "use_smooth", np.ones(len(fs), bool))
    me.update(calc_edges=True)
    uv = np.stack([us.ravel() * 0.5 + 0.5, vs.ravel()], 1)
    bl.fill(bl.uv(me, "UV"), "uv", uv[fs.ravel()].astype("f4").ravel())
    for k, q in (("petal", np.ones(n)), ("_shell", 2 * np.ones(n)), ("pu", us.ravel()), ("pv", vs.ravel())):
        bl.fill(bl.layer(me, k, "FLOAT", "POINT").data, "value", q.astype("f4"))
    return me

def pbr_mat(char: bool = False, unit: float = 1.0, glow: float = 1.62) -> bpy.types.Material:
    """the last petal: living tissue in real light (flora.py), with a drawn line along its rim, wine red and now and
    then lost, instead of black ink. unit: Blender units per metre (page.py: 10).
    char: belongs to the heroine's matte, the paint filter leaves it alone"""
    from blender.shots.ndsl import shader

    import bpy

    name = f"petal_tissue_{int(char)}_{unit:g}"
    if m := bl.find(bpy.data.materials, name):
        return m
    _m, g, done = shader(name)
    uv = g.tc("UV")
    t = flora.tissue_nodes(g, flora.tissue("hero"), uv)
    u = uv.x * 2.0 - 1.0
    v = uv.y
    e = g.abs(u)
    p = g.tc("Object") * (1000.0 / unit)  # millimetres
    lost = g.noise(g.xyz(v * 5.0, g.m("SIGN", u) * 3.0, 0.0), 1.0, detail=2)
    line = g.step(0.945, 0.985, e) * g.step(0.36, 0.60, lost) * g.step(0.0, 0.06, v)
    line = g.max(line, g.step(0.985, 1.0, v + e * e * 0.012) * 0.7)
    t.ref = t.ref * g.mix((1.0, 1.0, 1.0), (0.50, 0.24, 0.17), line * 0.85)
    t.tr = t.tr * g.mix((1.0, 1.0, 1.0), (0.62, 0.34, 0.24), line * 0.7)
    grain = g.noise(p * (9.0, 3.4, 9.0), 1.0, detail=3, rough=0.6)
    n = flora.bump(g, t.h * 0.9 + grain * 0.10, 0.00016 * unit, 0.85)
    sh = flora.tissue_bsdf(
        g=g,
        t=t,
        nrm=n,
        through=0.50,
        thin=0.26,
        rough=g.mix(0.36, 0.62, grain),
        spec=0.34,
        sheen=0.10,
        tint=(1.0, 0.62, 0.30),
        bright=(1.0, glow),
    )
    if char:
        flora.aov(g, "char", 1.0)
    return done(sh)

def toon_mat() -> bpy.types.Material:
    """the petal beside her: the same tissue, kept out of the paint filter"""
    return pbr_mat(char=True)

def light(
    ob: bpy.types.Object, power: float = 3.9, color: Point = (1.0, 0.92, 0.79), angle: float = 0.020
) -> bpy.types.Object:
    """its own sun, from exactly where the drawn light of the hand comes from (TOON_KEY), on nothing else; the low sun
    of the city is kept off it"""
    from char.lib import toon

    import bpy

    c = bpy.data.collections.new("PETAL_LIT")
    c.objects.link(ob)
    ls = bl.exact(bpy.data.lights.new("PetalSun", "SUN"), bpy.types.SunLight)
    ls.energy = power
    ls.color = color
    ls.angle = angle
    o = bpy.data.objects.new("PetalSun", ls)
    scene().collection.objects.link(o)
    o.parent = toon.key_light()
    o.light_linking.receiver_collection = c
    if s := bl.find(bpy.data.objects, "EmpireSun"):
        e = bpy.data.collections.new("PETAL_NOT")
        e.objects.link(ob)
        s.light_linking.receiver_collection = e
        e.collection_objects[0].light_linking.link_state = "EXCLUDE"
    return o

def shade_palm(names: tuple[str, str, str, str] = ("skin", "skin.hand", "nail", "hand_line")) -> None:
    """what the petal does to the drawn hand under it: no flat pink slab but a soft shadow, dark and brown where it
    touches, and orange where the light comes through the tissue.
    Two rays per sample towards the light (a disc of 7 degrees), two into the room above the skin; the answer
    multiplies the lit and the shaded colour of the drawing"""
    from blender.shots.ndsl import G, X
    from char.lib import toon

    import bpy

    for n in names:
        if not (m := bl.find(bpy.data.materials, n)) or not (t := bl.find((nt := tree(m)).nodes, "TOON")):
            continue
        g = G(nt)
        p = g.geo("Position")
        ns = g.geo("True Normal")
        ls = g.xyz(0, 0, 0)
        q = {
            "w": "rotation_quaternion[0]",
            "x": "rotation_quaternion[1]",
            "y": "rotation_quaternion[2]",
            "z": "rotation_quaternion[3]",
        }
        for k, e in enumerate(("2*(x*z+w*y)", "2*(y*z-w*x)", "1-2*(x*x+y*y)")):
            toon.drive(bl.node_of(ls.s).inputs[k], e, q)

        def feel(d: X, length: float, tries: int) -> tuple[Num, Num, Num, Num]:
            """-> (meets the petal, u and v at that place, distance); goes on through ink hulls (they lie a millimetre
            above the skin and would hide everything that rests on it)"""
            pos = p + ns * 0.0003
            go: Num = 1.0
            way: Num = 0.0
            hit: Num = 0.0
            pu: Num = 0.0
            pv: Num = 0.0
            far: Num = 0.0
            for _k in range(tries):
                ray = nt.nodes.new("ShaderNodeRaycast")
                items = bl.exact(ray, bpy.types.ShaderNodeRaycast).sample_attribute_items
                for a in ("petal", "pu", "pv", "_shell"):
                    _ = items.new("FLOAT", a)
                for a in ("petal", "pu", "pv", "_shell"):
                    put(ray.inputs[a], a)
                g.put(ray.inputs["Position"], pos)
                g.put(ray.inputs["Direction"], d)
                put(ray.inputs["Length"], length)
                o = ray.outputs
                on = X(g, o["Is Hit"]) * go
                w = way + X(g, o["Hit Distance"])
                is_ = on * (X(g, o["petal"]) > 0.5)
                hit = hit + is_
                pu = pu + is_ * X(g, o["pu"])
                pv = pv + is_ * X(g, o["pv"])
                far = far + is_ * w
                go = on * (X(g, o["petal"]) < 0.5) * (X(g, o["_shell"]) > 0.5)
                way = w
                pos = X(g, o["Hit Position"]) + d * 0.0002
            return hit, pu, pv, far

        occ: Num = 0.0
        ao: Num = 0.0
        col: Num = 0.0
        for k in range(2):
            r = g.white(p * (91731.0 + k * 7919.0), out="Color") - (0.5, 0.5, 0.5)
            h, pu, pv, far = feel(g.norm(ls + r * 0.11), 0.30, 3)
            uv = g.xyz(pu * 0.5 + 0.5, pv, 0.0)
            qs = flora.tissue_nodes(g, flora.tissue("hero"), uv, back=False, interp="Linear")
            occ = occ + h * 0.5
            col = (
                col
                + g.mix(
                    a=(1.0, 1.0, 1.0),
                    b=g.xyz(0.50, 0.385, 0.36) * g.step(-0.006, 0.007, far) + qs.tr * (0.47, 0.36, 0.26),
                    f=h,
                )
                * 0.5
            )
            r = g.white(p * (55291.0 + k * 6101.0), out="Color") - (0.5, 0.5, 0.5)
            h, _pu, _pv, d = feel(g.norm(ns + g.norm(r) * 0.95), 0.009, 2)
            ao = ao + h * g.step(0.0088, 0.0004, d) * 0.5
        f = col * g.mix((1.0, 1.0, 1.0), (0.46, 0.27, 0.21), g.pow(ao, 0.75) * 0.9)
        for s_ in ("Base", "Shade"):
            i = t.inputs[s_]
            src = X(g, fed) if (fed := bl.source(i)) else tuple(bl.vector(i))
            w = g.mix((1.0, 1.0, 1.0), f, 0.55) if s_ == "Shade" else f
            x = g.blend("MULTIPLY", src, w)
            _ = g.link(x.s, i)

# ------------------------------------------------------------------ how it falls
def fall(
    contact: Vector,
    f0: int,
    fc: int,
    rest: Quaternion,
    axis: Vector,
    right: Vector,
    up: Vector,
    depth: float = 0.27,
) -> Callable[[int], tuple[Vector, Quaternion]]:
    """-> function(frame) -> position, orientation.  It comes down past the lens and sinks away from it on a slanting
    line; flutter with side-slip: it hangs at the turning points, banks, and is
    fastest in the middle of a swing. The swings are timed backwards from the touch on frame fc; on the last frames it
    levels out on the cushion of air above the palm."""
    from mathutils import Quaternion, Vector

    t = (fc - f0) / 24.0
    ps = 0.92

    def ss(a: float, b: float, x: float) -> float:
        q = min(1.0, max(0.0, (x - a) / (b - a)))
        return q * q * (3 - 2 * q)

    wz = Vector((0, 0, 1))
    a_ = (right - wz * right.dot(wz)).normalized()
    b_ = bl.cross(wz, a_)

    def f(fr: int) -> tuple[Vector, Quaternion]:
        s = max(0.0, (fc - fr) / 24.0)
        ph = 2 * math.pi * s / ps + 0.35 * math.sin(s * 2.3)
        on = 1 - math.exp(-s / 0.13)
        side = (0.013 + 0.0125 * min(1, s) * (1 - 0.45 * ss(1.0, 1.7, s))) * math.sin(ph) * on
        hang = 0.0060 * (1 - math.cos(2 * ph)) * min(1, s * 1.8)  # up a little at each end of a swing
        d = depth * (s / t) ** 1.10 * (1 + 0.10 * math.sin(2 * ph + 0.6) * min(1, s) * (1 - ss(1.5, 1.9, s)))
        d *= 1 - 0.55 * math.exp(-s / 0.11) * min(1, s * 40)
        lift = 0.0105 * math.sin(ph * 0.5 + 0.5) * on + hang + 0.040 * ss(1.30, t, s)
        p = contact + axis * d + right * (side - 0.022 * ss(1.1, t, s)) + up * lift
        k = min(1, s * 3.0)
        roll = -math.radians(52) * math.cos(ph) * k * (1 - 0.25 * math.exp(-s))
        pitch = math.radians(21) * math.sin(ph * 0.5 + 1.1) * min(1, s * 2.4)
        yaw = math.radians(-78) * s + math.radians(13) * math.sin(ph) * min(1, s * 2)
        return p, Quaternion(wz, yaw) @ Quaternion(b_, roll) @ Quaternion(a_, pitch) @ rest

    return f

def settle(contact: Vector, rest: Quaternion, t: int) -> tuple[Vector, Quaternion]:
    """after the touch: one small rock on the belly, then still"""
    from mathutils import Quaternion, Vector

    e = math.exp(-t / 4.2)
    return contact + Vector((0, 0, 0.0007 * e * abs(math.sin(t * 0.55)))), Quaternion(
        (0.93, 0.37, 0), math.radians(9.0) * e * math.sin(t * 0.62)
    ) @ Quaternion((-0.37, 0.93, 0), math.radians(-6.0) * e * math.sin(t * 0.62 + 0.5) * (1 if t > 0 else 0)) @ rest
