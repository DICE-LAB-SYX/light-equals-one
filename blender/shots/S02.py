from __future__ import annotations

import os
import sys
from typing import Final

from blender.lib.opus_lib import Framing, cam_path, camera, empty, world
from blender.lib.shot import R, Shot
from char.lib import dyn, face, facedraw, toon
from common.bl import fcurves, find, lens, number, put, source, tree
from common.say import say

import bpy

S: Final[Shot] = Shot("S02", 114, 158, spp=72, vol_bounces=0)
OUT: Final[str] = R + "/shots/S02/face"
toon.AIR.silk = 0.0  # it is dark: only the contour of her hair may glow, the eye is all there is to see
# the slit of light: frame, half of the width that is fully lit, how far it takes to die away (metres on her face)
SLIT: Final[list[tuple[int, float, float]]] = [
    (133, -1.0, 0.0010),
    (134, 0.0046, 0.0054),
    (135, 0.0064, 0.0062),
    (136, 0.0078, 0.0068),
    (138, 0.0094, 0.0076),
    (141, 0.0107, 0.0083),
    (146, 0.0117, 0.0090),
    (152, 0.0125, 0.0095),
    (160, 0.0133, 0.0100),
]
T_SOFT: Final[float] = 0.0006  # face.SHADOW_SOFT

def _mixes(n: bpy.types.Node) -> bool:
    """is this the node that mixes light and shade, each colour by itself?"""
    return isinstance(n, bpy.types.ShaderNodeMix) and n.data_type == "VECTOR" and n.factor_mode == "NON_UNIFORM"

def _multiplies(n: bpy.types.Node) -> bool:
    return isinstance(n, bpy.types.ShaderNodeMath) and n.operation == "MULTIPLY"

def _softens(n: bpy.types.Node) -> bool:
    """is this the node that gives the drawn shadow of the fringe its random softness?"""
    return _multiplies(n) and not n.inputs[1].is_linked and abs(number(n.inputs[1]) - T_SOFT) < 1e-7

def slit(cx: float) -> None:
    """The upright slit of light, opened from its middle over her eye. It is not cut by a screen in front of her (a
    shadow has the edge of a knife): every point knows how far it lies outside the slit. The light dies away in a long
    soft slope,
    and red light goes deepest into skin, so the border glows: ivory, apricot, ember, dark. Hair takes no light at
    all, only its contour"""
    o = toon.key_light()
    done: list[str] = []
    for f, w, s in SLIT:
        o["slit_w"], o["slit_s"] = w, s
        for k in ("slit_w", "slit_s"):
            _ = o.keyframe_insert(f'["{k}"]', frame=f)
    for fc in fcurves(o):
        for k in fc.keyframe_points if "slit" in fc.data_path else ():
            k.interpolation = "CONSTANT" if k.co.x < 133.5 else "LINEAR"
    for g in [g for g in bpy.data.node_groups if g.name.startswith("OpusToon")]:
        if g.name != "OpusToonFace":
            put(g.nodes["GATE"].inputs[1], 0.0)
            continue
        b = toon.Builder(g)
        sp = b.n("ShaderNodeSeparateXYZ")
        b.link(b.n("ShaderNodeNewGeometry").outputs["Position"], sp.inputs[0])
        s_ = b.prop("slit_s")
        # 0 where the light begins to die .. 1 where it is gone
        out = b.math("ABSOLUTE", b.math("SUBTRACT", sp.outputs[0], cx))
        u = b.math("DIVIDE", b.math("SUBTRACT", out, b.prop("slit_w")), s_)
        c = b.n("ShaderNodeCombineXYZ")
        for i, (start, end) in enumerate(((0.04, 1.13), (0.01, 1.0), (0.0, 0.91))):
            r = b.n("ShaderNodeMapRange", interpolation_type="SMOOTHERSTEP")
            b.link(u, r.inputs["Value"])
            for k, v in (("From Min", start), ("From Max", end), ("To Min", 1.0), ("To Max", 0.0)):
                put(r.inputs[k], v)
            b.link(r.outputs[0], c.inputs[i])
        fa = b.n("ShaderNodeVectorMath", operation="SCALE")
        b.link(c.outputs[0], fa.inputs[0])
        e = b.math("ADD", u, b.math("DIVIDE", b.prop("slit_w"), s_))
        far = b.math("MULTIPLY", b.math("DIVIDE", e, 2.4), b.math("DIVIDE", e, 2.4))
        b.link(
            b.math("SUBTRACT", 1.0, b.math("MULTIPLY", 0.10, far, clamp=True)), fa.inputs["Scale"]
        )  # brightest in the middle
        mv = next(n for n in g.nodes if _mixes(n))
        if (t3 := source(mv.inputs[1])) is None:
            raise ValueError(f"nothing lights {g.name}")
        m = b.n("ShaderNodeVectorMath", operation="MULTIPLY")
        b.link(t3, m.inputs[0])
        b.link(fa.outputs[0], m.inputs[1])
        b.link(m.outputs[0], mv.inputs[1])
        done.append(g.name)
        # the drawn shadow of the fringe keeps a clean edge: the random softness that looks right from two metres is
        # sand from half a metre
        for n in g.nodes:
            if _softens(n):
                put(n.inputs[1], 0.0)
    say("SLIT", done)

def build(shot: Shot) -> None:
    rig = shot.cast()
    f0, f1 = shot.f0 - 2, shot.f1 + 2
    head = next(o for o in bpy.data.objects if o.name.startswith("head") and o.type == "MESH")
    if not os.path.exists(OUT + "/done"):
        raise FileNotFoundError("the eye is not painted yet: uv run film prepare --only eye")
    _ = face.apply_face(head, OUT)
    _ = face.see_through()
    # almost still: breath of wind in the fringe
    _ = dyn.bake(rig, f0, f1, wind=dyn.calm((1, 0.2, 0), k=0.8), preroll=30)
    ex, ez = 0.0365, facedraw.EYE_Z + facedraw.EYE_DY / 1000  # where the iris rests: 1.569 m
    for f, item, sh, rm in (
        (f0, 0.95, "#231A24", 0.18),
        (133, 0.95, "#231A24", 0.22),
        (134, 1.0, "#2C2029", 0.5),
        (140, 1.0, "#33242C", 0.5),
        (f1, 1.0, "#33242C", 0.45),
    ):
        _ = toon.set_key(
            direction=(0.0, 1, -0.015),
            key="#FFF0DE",
            shade=sh,
            level=item,
            rim=rm,
            rim_col="#C98A5E",
            line=0.16,
            soft=0.02,
            mid=0.0,
            frame=f,
        )
    slit(ex + 0.0012)
    if "--mats" in sys.argv:
        for m in bpy.data.materials:
            t = m.node_tree and find(m.node_tree.nodes, "TOON")
            if isinstance(t, bpy.types.ShaderNodeGroup):
                say("MAT", m.name, tree(t).name)
    fo = empty("focus", (ex, -0.0480, ez))
    cam = camera((ex + 0.012, -0.62, ez + 0.002), look=(ex, -0.08, ez), lens=330, fstop=22)
    lens(cam).dof.focus_object = fo  # sharp on the iris and the lashes; the fringe, two centimetres nearer, melts
    cam_path(
        cam=cam,
        keys=[
            Framing(f0, (ex + 0.020, -0.64, ez - 0.003), (ex - 0.004, -0.08, ez - 0.002), 318),
            Framing(134, (ex + 0.016, -0.62, ez), (ex - 0.003, -0.08, ez - 0.001), 330),
            Framing(f1, (ex + 0.006, -0.59, ez + 0.003), (ex + 0.0005, -0.08, ez), 372),
        ],
    )
    _ = world("#050406", 1.0)

S.run(build)
