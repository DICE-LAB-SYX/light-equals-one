from __future__ import annotations

from types import ModuleType
from typing import Final

from blender.lib.opus_lib import camera
from blender.lib.shot import Shot
from blender.shots import act_a as aa, seq
from blender.shots.ndsl import lin, shader
from blender.shots.worlds import keyed, sky
from char.lib import anim, toon
from char.lib.acting import FaceTrack
from char.lib.anim import Actor
from common import bl
from common.bl import lens, mesh, picked, put, tree
from common.kinds import Fingers, Point, xyz
from common.say import say

import bpy
from mathutils import Vector

# what her performance is made with: seq.heroine bakes her again when it changes
KIT: Final[ModuleType] = aa
S: Final[Shot] = Shot("S14", 1149, 1193, spp=96, mblur=True, shutter=0.35)
# her hair is lit from the side or from behind: every thread catches the light by itself (hairlook.py)
toon.AIR.silk = 0.7
T1: Final[int] = 1171
# the tip of her first finger when everything arrives (f1171): the foot of the stroke
TIP: Final[Point] = (-0.2424, -0.2553, 1.5586)
# the hand as a cup, while the four worlds rain into it
WAIT: Final[Fingers] = {
    "thumb": (-6, 2, 4, 24),
    "index": (12, 16, 9, 9),
    "middle": (17, 20, 11, 1),
    "ring": (22, 23, 12, 6),
    "pinky": (20, 22, 11, 13),
}

def act(actor: Actor) -> None:
    """The hand stands open like a cup in the storm of everything she has made, eyes narrowed. In the last seven
    frames it rises to meet it and two fingers close (f1171): the world weighs something, the hand gives a finger's
    breadth, and carries it.
    She looks at it, breathes out, the shoulders come down, and she closes her eyes: done."""
    actor.place((0, 0), yaw=-38)
    aa.own(actor)
    actor.life = 0.8
    p = Vector(TIP)
    w = aa.curve
    q = anim.rot(0, 0, -38)

    def body(v: Point) -> Point:
        return xyz(q @ Vector((-v[0], -v[1], v[2])))  # (out, forward, up) of her right side -> world

    # SALUTE: down with the weight, then in to her face and a little up
    off = w(
        keys=[
            (1138, (0.030, 0.062, -0.036)),
            (1152, (0.032, 0.066, -0.034)),
            (1160, (0.030, 0.062, -0.030)),
            (1165.5, (0.020, 0.044, -0.044)),
            (T1, (0, 0, 0)),
            (T1 + 2.4, (0.002, 0.006, -0.034)),
            (T1 + 6.5, (-0.004, 0.002, -0.016)),
            (1183, (-0.016, -0.006, -0.006)),
            (1190, (-0.024, -0.010, -0.006)),
            (1200, (-0.028, -0.012, -0.010)),
        ],
        soft=0.7,
    )
    fg = w(
        keys=[
            (1138, (0.26, 0.74, 0.56)),
            (1156, (0.28, 0.72, 0.58)),
            (1165, (0.16, 0.60, 0.74)),
            (T1, (0.06, 0.02, 1.0)),
            (T1 + 3, (0.05, -0.05, 1.0)),
            (1184, (0.02, 0.06, 1.0)),
            (1198, (-0.02, 0.10, 1.0)),
        ],
        soft=1.1,
    )
    pl = w(
        keys=[
            (1138, (-0.10, -0.52, 0.85)),
            (1156, (-0.12, -0.50, 0.86)),
            (1165, (0.12, -0.70, 0.62)),
            (T1, (0.50, -0.86, 0.0)),
            (1198, (0.46, -0.88, 0.0)),
        ],
        soft=1.1,
    )
    el = w(
        keys=[
            (1138, (0.62, -0.05, -0.78)),
            (1165, (0.66, -0.05, -0.75)),
            (T1, (0.60, 0.02, -0.80)),
            (1198, (0.58, 0.0, -0.81)),
        ],
        soft=1.2,
    )
    _ = actor.arm(
        sd="R",
        fn=actor.target(
            at=lambda t: p + Vector(body(off(t))),
            elbow=el,
            fingers=lambda t: body(fg(t)),
            palm=lambda t: body(pl(t)),
            space="world",
            tip="index",
        ),
        start=-1e9,
        end=1120,
    )
    _ = actor.hand("R", WAIT, -1e9, 1120, free=0.5)
    _ = actor.hand("R", seq.SEAL_HAND, 1163.5, T1 - 1.2, free=0.0)
    _ = actor.hand(
        "R", {**seq.SEAL_HAND, "index": (8, 5, 3, 3.5), "middle": (9, 6, 4, -2.5)}, T1 - 1.5, T1 + 1.5, "out", free=0.0
    )
    aa.flow(
        actor=actor,
        keys=[
            aa.Stance(f=1138, side=-0.012, fwd=-0.014, up=-0.006, hips=(-2, 0, 2), torso=(-3, -2, 2), face=(-2, 5, 3)),
            aa.Stance(f=1158, side=-0.012, fwd=-0.018, up=-0.006, hips=(-3, 0, 2), torso=(-5, -2, 3), face=(-1, 6, 5)),
            aa.Stance(f=1165, fwd=-0.004, up=-0.012, hips=(0, 0, 2), torso=(0, -1, 5), face=(1, 5, 4)),
            aa.Stance(f=T1, side=-0.004, fwd=0.012, up=0.004, hips=(1, 0, 1), torso=(0, 1, 6), face=(-1, 2, 0)),
            aa.Stance(f=T1 + 3, side=-0.010, fwd=0.016, up=-0.020, hips=(3, -1, 1), torso=(6, 0, 6), face=(6, -1, -3)),
            aa.Stance(f=T1 + 7.5, side=0.0, fwd=0.0, up=-0.004, hips=(0, 0.5, 0), torso=(-1, 1.5, 5), face=(2, -3, -6)),
            aa.Stance(f=1184, side=0.005, fwd=0.002, up=0.005, hips=(0, 1, 0), torso=(-2.2, 1.2, 4), face=(0, -5, -8)),
            aa.Stance(
                f=1190.5, side=0.008, fwd=0.0, up=0.0, hips=(0, 1.5, 0), torso=(-0.6, 1.5, 3), face=(-1.5, -6, -8)
            ),
            aa.Stance(f=1202, side=0.009, up=-0.006, torso=(0.5, 1.5, 3), face=(-1, -6, -8)),
        ],
        soft=1.2,
    )
    _ = actor.arm(
        sd="L",
        fn=actor.hang(
            swing=aa.curve([(1160, 4), (T1 + 3, -6), (1184, 5), (1195, 7)], 1.6),
            out=aa.curve([(1160, 8), (T1 + 3, 13), (1186, 7)], 1.6),
            bend=aa.curve([(1160, 16), (T1 + 3, 22), (1186, 24)], 1.6),
        ),
        start=-1e9,
        end=1120,
    )

    def at_(t: float) -> Vector:
        return p + Vector(body(off(t))) + Vector((0, 0, 0.07))

    _ = actor.look(at_, 1100, 1120, w=0.42)

# narrowed against the storm; from the flash on they are open, do not blink and do not leave the stroke: they go down
# with its weight and then slowly up along it, from its foot to its tip
FACE: Final[FaceTrack] = {
    "blink": [(1100, 0.20), (1160, 0.20), (1166, 0.10), (1169.5, 0.0), (1200, 0.0)],
    "squint": [(1100, 0.24), (1163, 0.24), (1169.5, 0.0), (1200, 0.0)],
    "wide": [(1163, 0.0), (T1, 0.40), (T1 + 6, 0.30), (1193, 0.36)],
    "brow_angle": [(1100, -0.30), (1165, -0.30), (T1 + 3, -0.22), (1193, -0.28)],
    "brow_raise": [(1100, -0.10), (T1, 0.06), (T1 + 8, 0.0), (1193, -0.02)],
    "gaze_x": [
        (1100, -0.25),
        (1158, -0.31),
        (1165, -0.44),
        (T1, -0.44),
        (1173, -0.38),
        (1176, -0.22),
        (1181, -0.14),
        (1190, -0.05),
        (1200, -0.04),
    ],
    "gaze_y": [
        (1100, -0.16),
        (1158, -0.15),
        (1165, 0.20),
        (T1, 0.23),
        (1173, 0.06),
        (1176, -0.20),
        (1179, -0.24),
        (1187, 0.18),
        (1190, 0.32),
        (1193, 0.34),
    ],
}

def build(shot: Shot) -> None:
    _ = sky([(-5, (0.0006, 0.0005, 0.0005)), (0, (0.0016, 0.0010, 0.0008)), (30, (0.0008, 0.0006, 0.0006))])
    _rig, a = seq.heroine(
        shot=shot,
        key="S14b",
        act=act,
        wind=seq.wind_mix(
            [(1090, "spin", (0, 0, 1), 0.62), (1150, "spin", (0, 0, 1), 0.42), (1172, "calm", (-1, 0, 0), 0.7)]
        ),
        f0=shot.f0,
        f1=shot.f1,
        track={
            **FACE,
            "iris_reflection": [(0, seq.stroke_png(seq.CACHE + "/iris_stroke.png"))],
            "reflection_size": [(0, 1.0)],
            "eye_glow": [(1149, 0.0), (T1 - 1, 0.10), (T1, 0.25), (1193, 0.25)],
        },
    )
    for n in tree(bpy.data.materials["skin.hand"]).nodes:
        if n.type == "GROUP" and "Hug" in n.inputs:
            put(n.inputs["Hug"], 0.40)
            # the lamp stands between her fingers and only grazes the back of the hand: the shadow of one knuckle
            # would cut the lit little finger to a point, like a thorn. On the hand alone the light leans half way to
            # the lens, and the shade begins a little earlier so that the hand stays round
            put(n.inputs["Threshold"], 0.15)
    tip = (a.fingertip(T1, "R", "index") + a.fingertip(T1, "R", "middle")) / 2
    ax = (tip.x, tip.y)
    z0, z1 = tip.z - 0.042, tip.z + 0.138
    say("stroke at", tuple(round(v, 3) for v in xyz(tip)))
    m, g, done = shader("stroke")
    u = g.tc("Generated").z
    _ = g.frame()
    lv = keyed(g, [(1149, 3.0), (1160, 6.0), (1169, 12.0), (T1, 34.0), (T1 + 3, 16.0), (T1 + 12, 10.0), (1193, 9.0)])
    e = g.step(0.0, 0.035, u) * g.step(1.0, 0.93, u)
    _ = done(g.addsh(g.transparent(), g.emission(lin("#FFF0D6"), lv * e)))
    _ = bpy.ops.mesh.primitive_cylinder_add(
        vertices=20, radius=0.0021, depth=z1 - z0, location=(ax[0], ax[1], (z0 + z1) / 2)
    )
    o = picked()
    o.name = "stroke"
    _ = mesh(o).materials.append(m)
    for f, k in ((1149, 0.55), (1165, 1.0), (T1 - 1, 1.35), (T1, 2.1), (T1 + 3, 1.15), (T1 + 10, 0.92), (1193, 0.90)):
        o.scale = (k, k, 1)
        _ = o.keyframe_insert("scale", frame=f)
    for f in range(shot.f0 - 1, shot.f1 + 2):
        p = tip if f <= T1 else (a.fingertip(f, "R", "index") + a.fingertip(f, "R", "middle")) / 2
        o.location = (p.x, p.y, p.z + (z0 + z1) / 2 - tip.z)
        # until the fingers close it stands where everything falls to, then it is theirs
        _ = o.keyframe_insert("location", frame=f)
    _ = seq.fall_into(ax, (z0, z1), shot.f0, T1)
    for name in ("HAIR", "HAIR_F"):
        nt = tree(bpy.data.materials[name])
        for n in nt.nodes:
            if n.type != "GROUP" or "Inside" not in n.inputs:
                continue
            # the painted light on the crown would stand as pale patches in the dark half
            put(n.inputs["Spec"], 0.35)
            put(n.inputs["CastScale"], 0.0)
            both = bl.source(n.inputs["Inside"])
            assert both is not None
            assert both.node is not None
            assert bl.exact(both.node, bpy.types.ShaderNodeMath).operation == "MAXIMUM"
            face = bl.source(both.node.inputs[0])
            assert face is not None
            # under a hard light only the roundness of the head makes shade on the hair, no lock throws one on the
            # next: otherwise the shallow groove beside the parting is one black hole. Inside = only the inner face of
            # the mantle, not the low places between two locks
            _ = nt.links.new(face, n.inputs["Inside"])
    cap = tree(bpy.data.materials["HAIR_CAP"])
    # the shell under the locks: where two locks part at the back of her head it would show as a black slit; here it
    # has the colour of the hair round it
    n = next(n for n in cap.nodes if n.type == "GROUP" and "DeepScale" in n.inputs)
    for k, v in (("Base", "#D96E45"), ("Shade", "#F07A45")):
        for item in list(n.inputs[k].links or ()):
            cap.links.remove(item)
        put(n.inputs[k], toon.lin(v))
    put(n.inputs["DeepScale"], 0.0)
    put(n.inputs["CastScale"], 0.0)
    hd = a.point(1160, "head", (0, -0.05, 1.57))
    for f, level, shade in ((1149, 0.95, "#7A4A34"), (1160, 0.85, "#5A3324"), (T1 - 1, 0.80, "#40241A")):
        _ = toon.set_key(
            direction=(0.93, 0.16, -0.05),
            key="#FFEBCB",
            shade=shade,
            rim=0.55,
            rim_col="#FFD9A0",
            level=level,
            line=0.34,
            bias=0.0,
            cast=0.0,
            frame=f,
        )
    # From the flash on the stroke between her fingers is the only lamp, and it is hard: it comes from her right and a
    # little from behind, one clean edge of shade runs down past her left eye over the cheek, the far side of the hair
    # and the dress sink into a cold dark, a thin line of light stands on the edge of the hair. Eyes and hand stay in
    # the light
    for f, level, shade in ((T1, 1.42, "#292B41"), (T1 + 5, 1.04, "#1B1C2D"), (1193, 1.0, "#191B2B")):
        _ = toon.set_key(
            direction=(0.96, -0.18, -0.14),
            key="#FFEBCB",
            shade=shade,
            rim=1.7,
            rim_col="#FFD9A0",
            level=level,
            line=0.34,
            bias=0.0,
            cast=1.0,
            frame=f,
            sky="#B2B8CC",
            ground="#C9A78E",
            soft=0.015,
            mid=0.30,
            deep=0.95,
            amb=0.9,
            pen=0.25,
            occ=1.2,
            trans=0.2,
            point=0.0,
            fall=1.0,
            at=(-0.218, -0.261, 1.612),
            kick=0.30,
            silk=0.05,
        )
    cam = camera((0, -1, 1.5), look=(0, 0, 1.5), lens=50)
    mid = Vector(((hd.x + ax[0]) / 2 + 0.05, (hd.y + ax[1]) / 2, 1.545))
    for f in range(shot.f0 - 1, shot.f1 + 2):
        u = (f - 1149) / 44
        d = 1.36 - 0.13 * (u * u * (3 - 2 * u))
        seq.set_cam(cam, f, (mid.x + 0.02, mid.y - d, 1.535), Vector((0, 1, 0.012)), 48)
    lens(cam).dof.use_dof = True
    lens(cam).dof.focus_distance = 1.36
    lens(cam).dof.aperture_fstop = 5.6

if __name__ == "__main__":
    S.run(build)
