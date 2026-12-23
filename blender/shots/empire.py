from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
import os
import time
from typing import final

from blender.lib.opus_lib import add_node, connect, new_mat
from blender.shots import empire_city, empire_door, empire_kit, empire_sea, empire_sky, empire_terrace, flora_inlay
from blender.shots.empire_base import CC, SUN, G, ctl, finish, follow, put
from blender.shots.empire_kit import Place, Tpl
from blender.shots.empire_mats import mats, mesh_from
from common import bl
from common.bl import material_cycles, scene, scene_cycles, setup, tree, world_cycles
from common.kinds import Point, xyz
from common.say import say

import bpy
from mathutils import Vector
import numpy as np


# ================================================================= models, sky and sun
def scatter(
    name: str,
    places: Sequence[Place],
    pieces: Mapping[str, Tpl],
    ms: list[bpy.types.Material],
    parent: bpy.types.Object | None = None,
    coll: bpy.types.Collection | None = None,
) -> bpy.types.Object:
    """thousands of trees, boats, stalls: one mesh of points and one node tree that puts instances of a few detailed
    models there"""
    kinds = sorted({p.model for p in places})
    no = {k: i for i, k in enumerate(kinds)}
    lib = bpy.data.collections.new(name + "_models")
    for k, i in no.items():
        lib.objects.link(bpy.data.objects.new(f"{name}_{i:03d}", mesh_from(pieces["inst_" + k], "emp_inst_" + k, ms)))
    me = bpy.data.meshes.new(name)
    a_all = np.array([p[1:] for p in places], np.float32)
    me.vertices.add(len(a_all))
    bl.fill(me.vertices, "co", a_all[:, :3].ravel())
    bl.layer(me, "k", "INT", "POINT").data.foreach_set("value", np.array([no[p.model] for p in places], np.int32))
    bl.layer(me, "a", "FLOAT", "POINT").data.foreach_set("value", a_all[:, 3])
    bl.layer(me, "s", "FLOAT", "POINT").data.foreach_set("value", a_all[:, 4])
    g = bl.geometry_group(name)
    _ = bl.plug(g, "Geometry", "NodeSocketGeometry")
    _ = bl.plug(g, "Geometry", "NodeSocketGeometry", "OUTPUT")
    n = g.nodes.new
    i = n("NodeGroupInput")
    q = n("NodeGroupOutput")
    ip = n("GeometryNodeInstanceOnPoints")
    ci = n("GeometryNodeCollectionInfo")
    bl.put(ci.inputs["Collection"], lib)
    bl.put(ci.inputs["Separate Children"], True)
    bl.put(ci.inputs["Reset Children"], True)
    bl.put(ip.inputs["Pick Instance"], True)
    cx = n("ShaderNodeCombineXYZ")

    def at(k: str, t: str) -> bpy.types.NodeSocket:
        a = n("GeometryNodeInputNamedAttribute")
        _ = setup(a, data_type=t)
        bl.put(a.inputs["Name"], k)
        return a.outputs["Attribute"]

    ls = g.links.new
    _ = ls(i.outputs[0], ip.inputs["Points"])
    _ = ls(ci.outputs[0], ip.inputs["Instance"])
    _ = ls(at("k", "INT"), ip.inputs["Instance Index"])
    _ = ls(at("a", "FLOAT"), cx.inputs[2])
    _ = ls(cx.outputs[0], ip.inputs["Rotation"])
    _ = ls(at("s", "FLOAT"), ip.inputs["Scale"])
    _ = ls(ip.outputs[0], q.inputs[0])
    o = put(name, me, parent=parent, coll=coll)
    _ = bl.nodes_modifier(o, g, "put")
    return o

def sky(strength: float = 1.0, amb: float = 1.25, path: str | None = None) -> bpy.types.World:
    """panorama made by empire_sky.py; camera and mirror rays see it as painted, diffuse light gets `amb` times as
    much"""
    path = path or empire_sky.FILE  # its name carries the version, so no shot can be rendered with an old sky
    if not os.path.exists(path):
        raise SystemExit("the sky is missing, make it: uv run film prepare --only sky")
    w = bl.world()
    w.use_nodes = True
    nt = tree(w)
    nt.nodes.clear()
    a = G(nt)
    o = nt.nodes.new("ShaderNodeOutputWorld")
    bg = nt.nodes.new("ShaderNodeBackground")
    d = a.v("NORMALIZE", nt.nodes.new("ShaderNodeTexCoord").outputs["Generated"])
    x, y, z = a.xyz(d)
    u = a.m("ADD", 0.5, a.m("DIVIDE", a.m("ARCTAN2", x, y), 2 * math.pi))
    v = a.m(
        "DIVIDE",
        a.m(
            "SUBTRACT",
            a.m("MULTIPLY", a.m("ARCSINE", a.m("MINIMUM", a.m("MAXIMUM", z, -1.0), 1.0)), 180 / math.pi),
            empire_sky.EL0,
        ),
        90 - empire_sky.EL0,
    )
    v = a.m("MINIMUM", a.m("MAXIMUM", v, 0.001), 0.9995)
    t = nt.nodes.new("ShaderNodeTexImage")
    image = bpy.data.images.load(path, check_existing=True)
    _ = setup(t, image=image)
    _ = setup(image.colorspace_settings, name="Linear Rec.709")
    _ = setup(t, interpolation="Linear")
    _ = setup(t, extension="REPEAT")
    connect(nt, a.comb(u, v, 0), t.inputs[0])
    lp = nt.nodes.new("ShaderNodeLightPath").outputs
    am = nt.nodes.new("ShaderNodeValue")
    follow(am.outputs[0], "amb", f"v*{amb}")
    _ = a.m("MULTIPLY", a.mix(a.m("MAXIMUM", lp["Is Camera Ray"], lp["Is Glossy Ray"]), (0, 0, 0), (1, 1, 1)), 1.0)
    k = a.m("MAXIMUM", lp["Is Camera Ray"], lp["Is Glossy Ray"])
    st = a.m("ADD", a.m("MULTIPLY", k, strength), a.m("MULTIPLY", a.m("SUBTRACT", 1.0, k), am.outputs[0]))
    connect(nt, t.outputs[0], bg.inputs[0])
    connect(nt, st, bg.inputs[1])
    connect(nt, bg.outputs[0], o.inputs[0])
    try:
        world_cycles(w).sampling_method = "MANUAL"
        world_cycles(w).sample_map_resolution = 512
    except Exception as e:
        say("world map", e)
    return w

def sunlight(
    power: float = 4.6, color: tuple[float, float, float] = (1.0, 0.75, 0.45), angle: float = 0.010
) -> bpy.types.Object:
    o = bpy.data.objects.new("EmpireSun", bpy.data.lights.new("EmpireSun", "SUN"))
    lamp = bl.sun_lamp(o)
    lamp.energy = power
    lamp.color = color
    lamp.angle = angle
    scene().collection.objects.link(o)
    o.rotation_mode = "QUATERNION"
    o.rotation_quaternion = (-Vector(xyz(SUN))).to_track_quat("-Z", "Y")
    return o

# ================================================================= cloud shadows
def cloud_shadow(
    z: float = 1500.0,
    scale: float = 1 / 950.0,
    dens: float = 0.82,
    cover: tuple[float, float] = (0.545, 0.615),
    drift: tuple[float, float] = (6.0, 2.0),
    size: float = 30000,
    lit: Sequence[Point] = ((0, 0, 430), (0, -900, 330), (-60, -560, 170)),
    seed: float = 0.0,
) -> bpy.types.Object:
    """a sheet of cloud that only shadow rays can see: broad moving patches of shade over city and sea"""
    me = bpy.data.meshes.new("CloudShade")
    h = size / 2
    me.from_pydata([(-h, -h, 0), (h, -h, 0), (h, h, 0), (-h, h, 0)], [], [(0, 1, 2, 3)])
    off = SUN[:2] / SUN[2] * z
    o = put("CloudShade", me, (CC[0] + off[0], CC[1] + off[1], z))
    m, nt, out = new_mat("emp_shade")
    a = G(nt)
    p = a.geo()["Position"]
    t = nt.nodes.new("ShaderNodeValue")
    follow(t.outputs[0], "wt")
    x, y, _z = a.xyz(p)
    q = a.comb(
        x=a.m("ADD", a.m("SUBTRACT", x, float(off[0])), a.m("MULTIPLY", t.outputs[0], drift[0])),
        y=a.m("ADD", a.m("SUBTRACT", y, float(off[1])), a.m("MULTIPLY", t.outputs[0], drift[1])),
        z=0.0,
    )
    n = a.noise(a.v("ADD", q, (seed * 977.0, 0, 0)), scale, 4, 0.52)
    xs, ys, _z = a.xyz(q)
    keep = None
    for lx, ly, lr in lit:  # places that always stay in the sun: (x,y) from the city centre, radius
        dd = a.m(
            "SQRT",
            a.m(
                "ADD",
                a.m("POWER", a.m("SUBTRACT", xs, float(CC[0] + lx)), 2.0),
                a.m("POWER", a.m("SUBTRACT", ys, float(CC[1] + ly)), 2.0),
            ),
        )
        kk = a.ss(dd, lr * 0.75, lr * 1.35, 1.0, 0.0)
        keep = kk if keep is None else a.m("MAXIMUM", keep, kk)
    if keep is not None:
        n = a.m("SUBTRACT", n, a.m("MULTIPLY", keep, 0.35))
    s = a.ss(n, cover[0], cover[1], 1.0, 1 - dens)
    tr = add_node(nt, "ShaderNodeBsdfTransparent")
    connect(nt, a.mix(s, (0, 0, 0), (1, 1, 1)), tr.inputs[0])
    connect(nt, tr.outputs[0], out.inputs["Surface"])
    me.materials.append(m)
    for k in ("visible_camera", "visible_diffuse", "visible_glossy", "visible_transmission", "visible_volume_scatter"):
        setattr(o, k, False)
    return o

# ================================================================= the whole city
@final
@dataclass(slots=True)
class City:
    """What stands in the scene: the root moves the city, the bells hang from their beam (rotation_euler.y rings them),
    the plan holds all models."""

    plan: empire_city.Plan
    root: bpy.types.Object
    coll: bpy.types.Collection
    bells: list[bpy.types.Object]
    sun: bpy.types.Object
    shade: bpy.types.Object
    sea: bpy.types.Object

def empire(window: bool = True, front: bool = True) -> City:
    """Build the whole city around CC (0,2200,0). Everything static is instanced from a few merged meshes (2.3 M
    polygons stored, 9 M shown), trees, boats and stalls are instances of a few detailed models (empire_city.INST): 5
    s to build once the plan is cached.
    options  window: rose window in the plane y=900 | front: the wall that carries it, seen from the city side
    always   24 districts, canal gates and bridges, her terrace on the great tower with podium and stroke of light, sky
             panorama, sun, water, cloud shadows
    dials    empire_base.ctl()['haze'|'amb'|'lights'|'cursor'|'wt'], all keyframable: thickness of the air (use .2 to
    .4 from high above), sky light, lit windows, brightness of the stroke of light
             behind her, world time in seconds (driven by the frame; replace the driver by keys to stop water and
             cloud shadows)
    numbers  24 petals: petal k is centred on (k+.5)*15 degrees from south; odd ones are long (tip radius 1000), even
    ones short (822); citadel radius 212, balustrade radius empire_city.TER_W; sun direction empire_base.SUN; she
    stands on the axis at z=empire_city.TER_Z, facing -Y
    around it  empire_terrace (lamps and silk on her balustrade), flora_inlay (the flower in her floor), empire_far
    (islands in the mist to the north), empire_sky (panorama), empire_life (birds, cloth, spray from numpy through
    mesh cache), bigsea (crown of the sea), empire_answers (roof flowers, ink ranges, stars by day), empire_act
    (her performance)"""
    t0 = time.time()
    plan = empire_city.build()
    ms = mats()
    ctl()["haze"] = 1.0
    coll = bpy.data.collections.new("EMPIRE")
    scene().collection.children.link(coll)
    root = bpy.data.objects.new("EMPIRE", None)
    coll.objects.link(root)
    root.location = xyz(CC)
    made: dict[str, bpy.types.Mesh] = {}

    def model(k: str) -> bpy.types.Mesh:
        if k not in made:
            made[k] = mesh_from(plan.pieces[k], "emp_" + k, ms)
        return made[k]

    def pt(
        n: str,
        k: str,
        loc: tuple[float, float, float] = (0, 0, 0),
        rz: float = 0.0,
        sc: float | tuple[float, float, float] = 1.0,
    ) -> bpy.types.Object:
        return put(n, model(k), loc, rz, sc, root, coll)

    nps = empire_city.NP
    life: list[Place] = []

    def grow(key: str, rz: float = 0.0) -> None:
        c, q = math.cos(rz), math.sin(rz)
        life.extend(
            p._replace(x=p.x * c - p.y * q, y=p.x * q + p.y * c, turn=p.turn + rz) for p in plan.places.get(key, ())
        )

    for k in range(nps):
        _ = pt(f"petal{k:02d}", f"petal{empire_city.KIND[k]}", rz=(k + 0.5) * 2 * empire_city.PH)
        grow(f"petal{empire_city.KIND[k]}", (k + 0.5) * 2 * empire_city.PH)
    for k in range(nps):
        _ = pt(f"sector{k:02d}", "sector" if k else "sector0", rz=k * 2 * empire_city.PH)
        grow("sector" if k else "sector0", k * 2 * empire_city.PH)
        if k not in (0, nps - 1):
            # the two beside the grand stairs would hide the bells
            _ = pt(f"spoke{k:02d}", "spoke", rz=(k + 0.5) * 2 * empire_city.PH)
    _ = pt("tower", "tower")
    # she stands on the podium: its top is exactly z=TER_Z, the floor lies POD lower
    floor = (0, -empire_city.TER_R, empire_city.TER_Z - empire_city.POD)
    _ = pt("terrace", "terrace", floor)
    _ = flora_inlay.pool(root, coll, floor)
    _ = empire_terrace.lamps(root, coll)
    _ = empire_door.air(root, coll)

    def span(k: int, r: int) -> tuple[float, float]:
        """canal k lies between petal k-1 and petal k, a long one and a short one: length of the bridge at radius
        r and how far its middle is off the axis"""
        w = [
            r * math.sin(empire_city.PH)
            - float(empire_city.half_width(r, empire_city.shape_of(empire_city.KIND[q % nps])))
            * math.cos(empire_city.PH)
            for q in (k - 1, k)
        ]
        return w[0] + w[1], (w[1] - w[0]) / 2

    def bridge(k: int, r: int, name: str, sy: float = 1.0, sz: float = 1.0) -> None:
        a = k * 2 * empire_city.PH
        g, o_ = span(k, r)
        _ = pt(
            n=name,
            k="bridge",
            loc=(r * math.sin(a) + o_ * math.cos(a), -r * math.cos(a) + o_ * math.sin(a), 0),
            rz=a,
            sc=(g / 66, sy, sz),
        )

    for k in range(nps):
        for r in (400, 520, 640):
            if k:
                bridge(k, r, f"bridge{k}_{r}", 1.0, 1.0 if r > 500 else 0.80)
        a = (k + 0.5) * 2 * empire_city.PH
        _ = pt(
            n=f"link{k}",
            k="bridge",
            loc=(237 * math.sin(a), -237 * math.cos(a), 0),
            rz=a + math.pi / 2,
            sc=(50 / 66, 1.0, 0.9),
        )
    bells: list[bpy.types.Object] = []
    _ = pt("stairs", "stairs")
    for rr, sx, _z0, zp, br in empire_city.BELLS:
        for sg in (-1, 1):
            e = bpy.data.objects.new(f"bell{rr}_{sg}", model("bell"))
            coll.objects.link(e)
            e.parent = root
            e.location = (sg * sx, -rr, zp + br * 1.0)
            e.scale = (br / 3.5, br / 3.5, br / 3.5)
            bells.append(e)  # origin = beam: rotate about y to ring
    for i, r in enumerate(empire_city.GATE_R):
        _ = pt(f"gate{i}", f"gate{i}", (0, -r, 0))
    _ = pt("mole", "mole")
    grow("mole")
    for r in (618, 497):
        g = empire_city.PH
        q = [r * math.sin(g) - float(empire_city.half_width(r, sh)) * math.cos(g) for sh in "LS"]
        _ = pt(f"bridge0_{r}", "bridge", ((q[1] - q[0]) / 2, -r, 0), 0, (sum(q) / 66, 0.8, 1.0))
    _ = scatter("EMPIRE_life", life, plan.pieces, ms, root, coll)
    if window:
        w0 = (0, 900, 150)
        st = bpy.data.objects.new("rose", model("rose"))
        coll.objects.link(st)
        st.location = w0
        gm = glass_mat()
        g = bpy.data.objects.new(
            "roseglass", mesh_from(plan.pieces["roseglass"], "emp_roseglass", [gm] * len(empire_kit.MATS))
        )
        coll.objects.link(g)
        g.location = w0
        if front:
            f = bpy.data.objects.new("south_front", model("front"))
            coll.objects.link(f)
            f.location = (0, 900, 0)
    _ = sky()
    sun = sunlight()
    shade = cloud_shadow()
    sea = empire_sea.build()
    scene_cycles(scene()).use_light_tree = False
    say("empire", round(time.time() - t0, 1), "s")
    return City(plan, root, coll, bells, sun, shade, sea)

def glass_mat() -> bpy.types.Material:
    """128 amber panes: translucent light, each with its own tone"""
    if made := bl.find(bpy.data.materials, "emp_rose"):
        return made
    m, nt, o = new_mat("emp_rose")
    a = G(nt)
    _ = a.attr("tint")
    r = a.attr("rnd")
    p = a.geo()["Position"]
    n = a.noise(p, 0.35, 4, 0.6)
    c = a.mix(a.ss(r, 0.0, 0.6), (1.0, 0.30, 0.045), (1.0, 0.52, 0.13))
    c = a.mix(a.ss(r, 0.7, 1.0), c, (1.0, 0.72, 0.32))
    c = a.mix(a.m("MULTIPLY", a.ss(n, 0.35, 0.7), 0.45), c, a.mix(1.0, c, (0.55, 0.32, 0.22), "MULTIPLY"))
    em = add_node(nt, "ShaderNodeEmission")
    connect(nt, c, em.inputs[0])
    bl.put(em.inputs[1], 1.5)
    tr = add_node(nt, "ShaderNodeBsdfTransparent")
    connect(nt, c, tr.inputs[0])
    ms = add_node(nt, "ShaderNodeMixShader")
    bl.put(ms.inputs[0], 0.86)
    connect(nt, tr.outputs[0], ms.inputs[1])
    connect(nt, em.outputs[0], ms.inputs[2])
    finish(nt, o, ms.outputs[0])
    material_cycles(m).emission_sampling = "NONE"
    return m
