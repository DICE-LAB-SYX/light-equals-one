from __future__ import annotations

import math
from typing import Final

from char.lib import toon
from char.lib.rig import Ctx
from char.modules import hands_tex
from char.modules.handnet import surface
from char.modules.hands_geo import (
    EL,
    FA,
    FINGERS,
    REST_CURL,
    SK,
    M,
    W,
    finger,
    nail,
    skin_weights,
    soft_normals,
    spread,
    ss,
    unit,
    webs_up,
    world,
)
from common.bl import exact, find, layer, mesh, pose, put, setup, source, tree, vector
from common.kinds import F64, Ints

import bpy
from mathutils import Matrix
import numpy as np


def _roll(y: F64, z: F64) -> float:
    y = unit(y)
    z = unit(z - y * np.dot(z, y))
    x = np.cross(y, z)
    return bpy.types.Bone.AxisRollFromMatrix(Matrix(np.stack([x, y, z], 1).tolist()))[1]

# how far the corner of a joint comes out at full bend: up, forward (metres), full bend (degrees)
KNOB: Final[tuple[tuple[float, float, float], ...]] = (
    (0.0027, 0.0006, 82.0),
    (0.0012, 0.0008, 90.0),
    (0.0004, 0.0004, 60.0),
)

def bones(ctx: Ctx) -> None:
    """finger bones (animated) and helpers that nobody has to animate:  x_<finger>1..3 turn by half of the joint and
    push the knuckle out,  x_wrist points along the forearm but turns with the hand,  x_half lies between it and the
    hand"""
    for sd, m in (("L", 1), ("R", -1)):
        mir = np.array([m, 1, 1.0])
        for f in FINGERS:
            j, d, ns = SK[f]
            jw = world(j)
            for k in range(3):
                y = (d[k] @ M.T) * mir
                z = (ns[k] @ M.T) * mir
                r = _roll(y, z)
                up = f"hand.{sd}" if k == 0 else f"{f}{k}.{sd}"
                _ = ctx.bone(f"{f}{k + 1}.{sd}", up, jw[k] * mir, jw[k + 1] * mir, r)
                if k or f != "thumb":
                    _ = ctx.bone(f"x_{f}{k + 1}.{sd}", up, jw[k] * mir, (jw[k] + (jw[k + 1] - jw[k]) * 0.4) * mir, r)
        for n in ("x_wrist", "x_half"):
            _ = ctx.bone(f"{n}.{sd}", f"hand.{sd}", W * mir, (W + (EL - W) * (0.35 if n == "x_wrist" else 0.2)) * mir)
    ctx.after.append(constrain)

def constrain(rig: bpy.types.Object) -> None:
    """what the helper bones do when the rig stands"""
    bs = pose(rig).bones
    for sd in "LR":
        for f in FINGERS:
            for k in range(3):
                if k == 0 and f == "thumb":
                    continue
                b = bs[f"x_{f}{k + 1}.{sd}"]
                joint = f"{f}{k + 1}.{sd}"
                c = setup(b.constraints.new("COPY_ROTATION"), target=rig, subtarget=joint)
                c.owner_space = c.target_space = "LOCAL"
                c.influence = 0.5
                up, fw, full = KNOB[k]
                t = setup(b.constraints.new("TRANSFORM"), target=rig, subtarget=joint)
                t.owner_space = t.target_space = "LOCAL"
                _ = setup(
                    node=t,
                    map_from="ROTATION",
                    from_rotation_mode="SWING_TWIST_X",
                    map_to="LOCATION",
                    map_to_z_from="X",
                    map_to_y_from="X",
                    from_min_x_rot=0.0,
                    from_max_x_rot=math.radians(full - REST_CURL[f][k]),
                    to_max_y=fw,
                    to_max_z=-up,  # local Z looks towards the palm
                )
        _ = setup(
            node=bs[f"x_wrist.{sd}"].constraints.new("DAMPED_TRACK"),
            target=rig,
            subtarget=f"forearm.{sd}",
            head_tail=0.0,
            track_axis="TRACK_Y",
        )
        c = setup(bs[f"x_half.{sd}"].constraints.new("COPY_ROTATION"), target=rig, subtarget=f"x_wrist.{sd}")
        c.owner_space = c.target_space = "LOCAL"
        c.influence = 0.5

def hand_skin(png: str) -> bpy.types.Material:
    """her skin with blood in it: vertex colour `blood` times the painted lines, on the lit and on the shaded tone.
    Tones that belong to hands alone are linked in, so that toon.MATTER (shared with the neck) leaves them"""
    m = toon.toon("skin.hand", "skin", threshold=-0.008, tones=toon.Tones(term=toon.SKIN_EDGE))
    nt = tree(m)
    g = nt.nodes["TOON"]
    if find(nt.nodes, "HAND"):
        return m
    at = nt.nodes.new("ShaderNodeAttribute")
    _ = setup(at, attribute_name="blood")
    at.name = "HAND"
    tx = nt.nodes.new("ShaderNodeTexImage")
    _ = setup(tx, image=bpy.data.images.load(png, check_existing=True), interpolation="Cubic")
    uv = nt.nodes.new("ShaderNodeUVMap")
    _ = setup(uv, uv_map="UV")
    _ = nt.links.new(uv.outputs[0], tx.inputs[0])

    b = toon.Builder(nt)

    def mul(p: bpy.types.NodeSocket | tuple[float, ...], q: bpy.types.NodeSocket) -> bpy.types.NodeSocket:
        x = b.n("ShaderNodeMix", data_type="RGBA", blend_type="MULTIPLY", clamp_result=False)
        put(x.inputs[0], 1.0)
        b.link(q, x.inputs[7])
        b.set(x.inputs[6], p)
        return x.outputs[2]

    n = b.noise(b.attr("rest"), 390.0, 1.6, 0.55)
    px = b.math("MULTIPLY", b.n("ShaderNodeCameraData").outputs["View Distance"], b.prop("pxk"))
    k = b.math(
        "MULTIPLY",
        b.math("MULTIPLY", b.math("SUBTRACT", n, 0.5), b.prop("grain")),
        b.ramp(b.math("DIVIDE", 0.0025, px), 2.0, 6.0),
    )
    c = b.n("ShaderNodeCombineColor")
    for i, w in enumerate((-0.03, -0.17, -0.20)):
        b.link(b.math("MULTIPLY_ADD", k, w, 1.0), c.inputs[i])
    f = mul(mul(at.outputs["Color"], tx.outputs[0]), c.outputs[0])
    pale = b.n("ShaderNodeMix", data_type="RGBA")
    put(pale.inputs[0], 0.58)
    put(pale.inputs[6], (*(1 / hands_tex.TOP,) * 3, 1))
    _ = nt.links.new(f, pale.inputs[7])  # in the shade blood shows less, or brown shade turns to red
    for name, q in (("Base", f), ("Shade", pale.outputs[2])):
        plain = (*(x * hands_tex.TOP for x in vector(g.inputs[name])[:3]), 1)
        b.link(mul(plain, q), g.inputs[name])
    leave = b.n("ShaderNodeVectorMath", operation="SCALE")
    put(leave.inputs["Scale"], LEAVE)
    b.link(b.n("ShaderNodeNewGeometry").outputs["Normal"], leave.inputs[0])
    b.link(leave.outputs[0], g.inputs["Jitter"])
    hold(nt, g, TONES)
    return m

# rays that look for shadow leave the skin some 5 degrees steeper than the light comes: under a grazing lamp (S14) one
# knuckle does not throw a black hole beside the next
LEAVE: Final[float] = 0.08

def hold(nt: bpy.types.ShaderNodeTree, g: bpy.types.Node, tones: dict[str, float]) -> None:
    """link numbers into the toon node: a linked socket is not touched by toon.finish_all"""
    for k, v in tones.items():
        n = nt.nodes.new("ShaderNodeValue")
        put(n.outputs[0], v)
        _ = nt.links.new(n.outputs[0], g.inputs[k])

# RimDepth: a ray may run a long way inside a hand seen from its end. SSS: the red edge narrower than on the neck,
# blood is painted here
TONES: Final[dict[str, float]] = {"RimScale": 0.55, "RimDepth": 0.16, "SSS": 0.36, "Term": 0.15}

def nail_skin(png: str) -> bpy.types.Material:
    """rose plate with one soft light: where the plate mirrors the lamp, wide along the finger, narrow across"""
    m = toon.toon("nail", "#F8CFC4", threshold=0.10, image=png, mult=(0.84, 0.63, 0.59))
    nt = tree(m)
    g = nt.nodes["TOON"]
    if find(nt.nodes, "SHEEN"):
        return m
    b = toon.Builder(nt)
    ge = b.n("ShaderNodeNewGeometry")
    light = toon.towards_light(nt)
    h = b.vector_math("NORMALIZE", b.vector_math("ADD", b.vector_math("SCALE", ge.outputs["Incoming"], k=1.25), light))
    s = b.ramp(b.vector_math("DOT_PRODUCT", ge.outputs["Normal"], h, out=1), 0.885, 0.996)
    for k, w in (("Base", 0.62), ("Shade", 0.22)):
        i = g.inputs[k]
        o = b.mix(b.math("MULTIPLY", s, w), exact(source(i), bpy.types.NodeSocket), (1.0, 0.955, 0.925, 1.0))
        b.link(o, i)
    nt.nodes[-1].name = "SHEEN"
    hold(nt, g, {"SSS": 0.25, "Term": 0.0, "RimScale": 0.55, "RimDepth": 0.16})
    return m  # lit side: beside the edge, on a slope, where the light falls straight

LINE: Final[str] = "#954B3A"  # toon.INKMAP['skin'], in a material of its own

def ink() -> None:
    """the contour of the hand: runs out before it reaches the bottom of a web, where the hulls of two fingers would
    cut through each other"""
    m = toon.line_mat("LINE_" + LINE, LINE)
    nt = tree(m)
    if find(nt.nodes, "WEB"):
        return
    mx = next(n for n in nt.nodes if n.type == "MIX_SHADER")
    f = exact(source(mx.inputs[0]), bpy.types.NodeSocket)
    a = nt.nodes.new("ShaderNodeAttribute")
    _ = setup(a, attribute_name="web")
    a.name = "WEB"
    k = nt.nodes.new("ShaderNodeMath")
    _ = setup(k, operation="SUBTRACT", use_clamp=True)
    put(k.inputs[0], 1.0)
    _ = nt.links.new(a.outputs["Fac"], k.inputs[1])
    u = nt.nodes.new("ShaderNodeMath")
    _ = setup(u, operation="MULTIPLY")
    _ = nt.links.new(f, u.inputs[0])
    _ = nt.links.new(k.outputs[0], u.inputs[1])
    _ = nt.links.new(u.outputs[0], mx.inputs[0])

def build(ctx: Ctx) -> None:
    bones(ctx)
    vs, fs = surface()
    nh = soft_normals(vs, fs)
    wt = spread(skin_weights(vs), vs, fs, nh)
    vw = world(vs)
    ns = webs_up(vs, nh) @ M.T
    blood = hands_tex.blood(vs, nh, fs)
    uv, got = hands_tex.chart(vs, fs, nh)
    png = hands_tex.paint(vs, nh, got)
    uv = uv.reshape(-1, 4, 2)
    skin = hand_skin(png)
    nm = nail_skin(hands_tex.nail_map())
    near = np.sort(np.stack([finger(vs, f) for f in FINGERS], 1), 1)[:, 1]
    # thinner ink where two fingers touch. Never thinner than a quarter of a millimetre: rays that step over the hull
    # would step over the skin as well
    line = np.clip((0.046 - vs @ FA) / 0.03, 0, 1) * (1 - 0.76 * ss(0.0050, 0.0012, near) * ss(0.074, 0.080, vs[:, 0]))
    web = ss(0.0048, 0.0022, near) * ss(0.0765, 0.0805, vs[:, 0])
    ink()
    for sd, m in (("L", 1), ("R", -1)):
        mir = np.array([m, 1, 1.0])
        fl = fs if m > 0 else fs[:, ::-1]

        def tidy(ds: dict[str, F64]) -> list[tuple[str, Ints, F64]]:
            return [(f"{b}.{sd}", np.nonzero(w > 0.004)[0], w[w > 0.004]) for b, w in ds.items() if (w > 0.004).any()]

        o = ctx.mesh(
            name="hand_" + sd,
            v=vw * mir,
            fs=fl.tolist(),
            mats=skin,
            weights=tidy(wt),
            uv=(uv if m > 0 else uv[:, ::-1]).reshape(-1, 2),
            outline=0.0014,
            normals="keep",
            thick_w=line,
            line=LINE,
        )
        _ = mesh(o).normals_split_custom_set_from_vertices((ns * mir).tolist())
        layer(mesh(o), "blood", "FLOAT_VECTOR", "POINT").data.foreach_set("vector", blood.astype(np.float32).ravel())
        layer(mesh(o), "web", "FLOAT", "POINT").data.foreach_set("value", web.astype(np.float32))
        xs: list[F64] = []
        fc: list[tuple[int, ...]] = []
        us: list[F64] = []
        gs: dict[str, Ints] = {}
        k = 0
        for f in FINGERS:
            v, q, uvn = nail(f)
            xs.append(v)
            fc += [tuple(i + k for i in (p if m > 0 else p[::-1])) for p in q]
            us.append(uvn)
            gs[f"{f}3.{sd}"] = np.arange(k, k + len(v))
            k += len(v)
        _ = ctx.mesh(
            name="nails_" + sd,
            v=world(np.concatenate(xs)) * mir,
            fs=fc,
            mats=nm,
            weights=[(b, i, np.ones(len(i))) for b, i in gs.items()],
            uv=np.concatenate(us),
            outline=0.0009,
        )
