from __future__ import annotations

from collections.abc import Callable
import math
from typing import Final

from blender.lib.opus_lib import Framing, cam_path, camera
from blender.lib.shot import Shot
from blender.shots import act_a as aa, act_kit, adagio, cathedral, peel
from blender.shots.rose_hall import rose_hall
from blender.shots.window import (
    SEAT,
    STEP,
    WIN,
    dust,
    light_her,
    shaft_lamp,
    steps_ground,
    steps_height,
)
from char.lib import anim, dyn, toon
from char.lib.acting import Sway
from common.bl import scene, scene_cycles
from common.kinds import F32, F64, Bools, Fingers, Point

import bpy
from mathutils import Vector
import numpy as np

S: Final[Shot] = Shot("S16", 1284, 1418, spp=48, vol_bounces=0)
# her hair is lit from the side or from behind: every thread catches the light by itself (hairlook.py)
toon.AIR.silk = 0.65
# the hand closes (bar 29.3) | the wide view, on the strongest note | the pull, on the only drum hit of the adagio
HOLD: Final[int] = 1306
CUT: Final[int] = 1323
PULL: Final[int] = 1330
DROP: Final[int] = 1379  # note of bar 31: the thread comes loose up in the vault
HER: Final[Point] = (0.0, SEAT[1], SEAT[2])
TH: Final[tuple[float, float]] = (0.33, SEAT[1] + 0.40)  # where the thread hangs, a little to her right

def ez(f: float, a: int, b: int, k: float = 1.0) -> float:
    u = max(0.0, min(1.0, (f - a) / (b - a)))
    return (u * u * (3 - 2 * u)) ** k

def hand_z(f: float) -> float:
    return HER[2] + 1.440 - 0.42 * ez(f, PULL - 3, PULL + 9, 1.35)  # height of the closed hand on the thread

# four fingers close round the thread, the thumb locks them
FIST: Final[Fingers] = {
    "thumb": (0, 24, 49, 15),
    "index": (58, 90, 51, 0),
    "middle": (76, 98, 49, 0),
    "ring": (77, 100, 49, -2),
    "pinky": (74, 91, 48, -5),
}
# middle of the hollow in that fist from the wrist, and its direction from the little finger to the first (rest pose,
# measured on the skinned hand)
HOLLOW: Final[Point] = (-0.0187, -0.0006, -0.0681)
CHANNEL: Final[Point] = (0.1406, -0.9236, -0.3566)

def thread(f: float) -> F64:
    """The thread as a polyline: hangs from the crown of the vault, gives a little where she holds it, falls when it
    has come loose, ends as short as a pen."""
    x, y = TH
    top = 60.9
    low = HER[2] + 0.02
    if f >= DROP:
        u = (f - DROP) / 30.0
        top = max(low + 0.17, 60.9 - 60.6 * u**1.75)
    zh = min(hand_z(f), top)
    zs = np.r_[np.linspace(low, zh, 5), np.linspace(zh, top, 18)[1:]] if top > zh + 0.02 else np.linspace(low, top, 22)
    sway = 0.05 * math.sin(f * 0.35) * math.exp(-max(0, f - PULL) / 14.0) * (f > PULL)
    return np.stack(
        [np.full(len(zs), x) + sway * np.sin(np.clip((zs - zh) / 60, 0, 1) * math.pi * 3), np.full(len(zs), y), zs], 1
    )

# how far she comes in to the light while she gets up: so near that both elbows are bent when she holds it
IN: Final[tuple[float, float]] = (0.125, 0.145)
# the same fist of the other hand
HOLLOW_L: Final[Point] = (0.0187, -0.0006, -0.0681)
CHANNEL_L: Final[Point] = (-0.1406, -0.9236, -0.3566)

def left_z(f: float) -> float:
    # the left hand closes a hand's breadth above the right one (below it there is only her own forearm) and draws
    # down to it
    return hand_z(f) + 0.122 - 0.022 * ez(f, 1315, 1322)

def perform(rig: bpy.types.Object) -> anim.Actor:
    """She has decided, and both hands take it. The eyes are on the light before anything moves. The right hand pushes
    off the knee, the elbow goes first, the wrist hangs,
    then the fingers reach and touch it (1302); it closes (1306.5) and draws her in, she comes close, the left hand
    comes up and takes hold under the right one (1314). She looks where it leads, breathes in; the grip settles,
    shoulders and elbows sink: now (1317-1322).
    She pulls with both hands and her whole weight. Then she stands in what comes down and lets go."""
    a = anim.Actor(rig, ground=steps_ground)
    a.place((HER[0], HER[1]), yaw=180)
    _ = adagio.alone(a)
    g = Vector((HER[0] + IN[0], HER[1] + IN[1], 0))

    def st(sd: str, w: float = 0.0, f: float = 0.0, toe: float = 5.0) -> tuple[Vector, float]:
        return a.stand(sd, g, 180.0, w, f, toe)

    a.flow = lambda t: 0.45 if t < CUT else 0.8

    def come(t: float) -> float:
        return 0.72 * ez(t, 1287, 1305) + 0.28 * ez(t, 1297, 1311)

    _ = a.ly("root.x", lambda t: HER[0] + IN[0] * come(t), 1286, 1287)
    _ = a.ly("root.y", lambda t: HER[1] + IN[1] * come(t), 1286, 1287)
    a.step("L", 1290, 1303, *st("L", 0.0, -0.02), h=0.045)
    # the first foot gets her up, the second one brings her in
    a.step("R", 1301.0, 1310.5, *st("R", 0.014, 0.085, 12.0), h=0.026)
    # the right hand
    # open, a little hollow: a hand on its way to take something
    catch: Fingers = {
        "thumb": (2, 2, 4, 22),
        "index": (10, 14, 10, 5),
        "middle": (14, 18, 12, 1),
        "ring": (20, 22, 13, -1),
        "pinky": (24, 24, 14, -6),
    }
    # the fingers go to the light before the wrist does: with a hanging hand it looks like a paw
    _ = aa.arm(
        actor=a,
        sd="R",
        keys=[
            aa.Reach(f=1284, at=(0.05, 0.50, -0.68), el=(0.80, -0.45, -0.40), roll=42, flex=10, hand="court"),
            aa.Reach(f=1289.5, at=(0.10, 0.46, -0.58), roll=34, flex=10),
            aa.Reach(f=1296, at=(0.20, 0.45, -0.27), el=(0.88, -0.26, -0.40), roll=6, flex=-4, dev=-2, hand=catch),
            aa.Reach(f=1302.3, at=(0.21, 0.55, 0.02), el=(0.76, -0.32, -0.56), roll=-20, flex=-12, dev=-2),
            aa.Reach(f=1312, at=(0.20, 0.50, 0.05), roll=-22),
        ],
        soft=1.6,
        start=1283,
        end=1288,
        lead=3.0,
        drag=0.35,
    )

    def turn(t: float) -> float:
        return math.radians(-24 + 44 * ez(t, PULL - 1, PULL + 10))

    _ = a.arm(
        sd="R",
        fn=peel.held_stick(
            actor=a,
            tipoff=HOLLOW,
            rest_dir=CHANNEL,
            at=lambda t: Vector((TH[0], TH[1], hand_z(t) - 0.016 * ez(t, 1315, 1321))),
            pen=(0, 0, 1),
            fingers=lambda t: (math.sin(turn(t)), math.cos(turn(t)), 0.25),
            elbow=lambda t: (
                Vector((0.88, -0.30, -0.42))
                .lerp(Vector((0.62, -0.50, -0.70)), ez(t, 1311, 1321))
                .lerp(Vector((0.35, -0.55, -0.75)), ez(t, PULL - 1, PULL + 10))
            ),
        ),
        start=HOLD - 6,
        end=HOLD,
        e="io",
        lock=True,
    )
    # the fist stands upright, web of the thumb on top: the thread runs down through it, the fingers in front of it
    _ = a.hand("R", FIST, HOLD - 3, HOLD + 3.5, "out")
    # the left one: stays on the knee while the legs push, floats up before her waist, looks for the light, closes a
    # beat after the other
    _ = aa.arm(
        actor=a,
        sd="L",
        keys=[
            aa.Reach(f=1290, at=(0.10, 0.46, -0.62), el=(0.80, -0.46, -0.38), roll=40, flex=14, hand="court"),
            aa.Reach(f=1296.5, at=(0.09, 0.37, -0.53), el=(0.78, -0.46, -0.42), roll=30, flex=8, hand="elegant"),
            aa.Reach(f=1303.5, at=(-0.05, 0.38, -0.19), el=(0.80, -0.34, -0.50), roll=8, flex=2),
            aa.Reach(f=1310.3, at=(-0.22, 0.52, 0.15), el=(0.68, -0.42, -0.60), roll=-6, flex=6),
        ],
        soft=2.2,
        start=1288,
        end=1296,
        lead=2.6,
        drag=0.35,
    )

    def ltn(t: float) -> float:
        return math.radians(52 - 22 * ez(t, PULL - 1, PULL + 10))

    _ = a.arm(
        sd="L",
        fn=peel.held_stick(
            actor=a,
            tipoff=HOLLOW_L,
            rest_dir=CHANNEL_L,
            at=lambda t: Vector((TH[0], TH[1], left_z(t))),
            pen=(0, 0, 1),
            fingers=lambda t: (math.sin(ltn(t)), math.cos(ltn(t)), 0.18),
            sd="L",
            elbow=(0.60, -0.48, -0.70),
        ),
        start=1303.5,
        end=1313.0,
        e="sine",
        lock=True,
        until=PULL + 12,
        out=16,
    )
    _ = a.hand("L", catch, 1302, 1309.5)
    _ = a.hand("L", FIST, 1310.5, 1317, "out", until=PULL + 11, out=7)
    # the trunk: up and over, in to the light, up along it, down into the grip
    # DROP: what she pulled at is gone, the arm feels it first
    _ = a.sway(
        [
            Sway(f=1291),
            Sway(f=1303, go=1291, side=-0.016, torso=(5, -2, -9), hips=(0, -1.5, -4), face=(0, 2, 2), late=-3),
            Sway(
                f=1310,
                go=1297.5,
                up=-0.006,
                side=-0.016,
                fwd=0.014,
                hips=(1, -2, -6),
                torso=(1.0, -2, -13),
                face=(-3, -1, 6),
                late=-2,
            ),
            Sway(
                f=1318,
                go=1311,
                up=0.012,
                side=-0.014,
                fwd=0.022,
                hips=(0, -2, -7),
                torso=(-9.5, -2, -14),
                face=(-1, -3, 8),
                late=-3,
            ),
            Sway(
                f=1323,
                go=1317.5,
                up=-0.012,
                side=-0.006,
                fwd=0.006,
                hips=(2, -1, -6),
                torso=(-1, -1, -13),
                face=(1, -1, 7),
            ),
            Sway(
                f=PULL - 1,
                go=PULL - 8,
                up=0.010,
                side=-0.016,
                fwd=0.018,
                hips=(0, -1, -6),
                torso=(-7, 1, -11),
                face=(-3, 0, 5),
            ),
            Sway(
                f=PULL + 9,
                go=PULL - 1,
                up=-0.125,
                side=0.020,
                fwd=-0.070,
                hips=(9, 2, -7),
                torso=(14, 3, -11),
                face=(-12, -2, 6),
                late=-3,
                over=0.03,
            ),
            Sway(
                f=PULL + 44,
                go=PULL + 16,
                up=-0.008,
                side=0.010,
                fwd=-0.03,
                hips=(0, 0, -3),
                torso=(-3, 1, -4),
                face=(-5, 0, 2),
            ),
            Sway(f=DROP + 5, go=DROP, up=-0.016, torso=(3, 0, -2), face=(5, 0, 0), over=0.12),
            Sway(f=1412, go=1390, up=0.0, side=0.0, fwd=0.0, hips=(0, 0, 0), torso=(-2, 0, 0), face=(-7, 0, 0)),
        ]
    )
    a.step("L", PULL - 1, PULL + 8, *st("L", 0.03, -0.24, 16.0), h=0.035, touch=14, flat=5)
    a.step("L", 1388, 1402, *st("L", 0.0, -0.03), h=0.03)  # one foot back: she pulls with the ground
    _ = a.arm("L", a.wristed((0.62, 0.10, -0.64), (0.35, -0.80, -0.45), roll=20, flex=-6), PULL + 10, PULL + 24, "sine")
    _ = a.arm("L", a.hang(swing=-5, out=3, bend=18, twist=4, wrist=6, drop=2), PULL + 30, PULL + 58, "sine")
    _ = a.hand("L", "elegant", PULL + 12, PULL + 22)
    _ = a.look(lambda t: Vector((TH[0], TH[1], HER[2] + 1.62)), 1284, 1296)
    _ = a.look(lambda t: Vector((0.1, HER[1] + 9.0, HER[2] + 5.5)), HOLD + 3, HOLD + 12)
    _ = a.look(lambda t: Vector((0.0, HER[1] + 30.0, HER[2] + 3.0)), PULL - 6, PULL + 4)
    _ = a.look(lambda t: Vector((0.0, HER[1] + 26.0, HER[2] + 16.0)), PULL + 22, PULL + 50)
    # the chest opens and the neck lengthens, the head goes up only so far that chin and jaw stay a line seen from
    # below; the last degrees are looked with the eyes
    a.glance = lambda t, gaze: (
        gaze[0] - 7.0 * ez(t, HOLD + 2, HOLD + 8) * (1 - ez(t, PULL - 5, PULL + 3)),
        gaze[1],
    )
    _ = a.hand("R", "open", 1402, 1411)
    _ = a.arm("R", a.hang(swing=-5, out=2, bend=18, twist=4, wrist=5, drop=2), 1404, 1426, "sine")
    _ = a.bake(1230, 1424)
    _ = dyn.bake(
        rig=rig,
        f0=1240,
        f1=1422,
        wind=dyn.mix(
            (1240, dyn.calm((0.3, -1, 0))),
            (1329, dyn.calm((0, -1, 0))),
            (1336, dyn.sea_breeze((0.15, -1, 0.1), k=0.8)),
            (1360, dyn.calm((0.2, -1, 0), k=0.8)),
            (1420, dyn.calm((0.2, -1, 0), k=0.6)),
        ),
        preroll=100,
        floor=steps_height,
    )
    return a

def eyes_of(rig: bpy.types.Object) -> None:
    """her face in the near picture: the eyes find the light first, blink while the head turns, go up along it, come
    down to what she is going to do"""

    def q(x: float, y: float, z: float) -> Callable[[int], tuple[float, float, float]]:
        return lambda f: (x, y, HER[2] + z)

    g = act_kit.eyes(
        rig=rig,
        plan=[
            (1270, q(0.05, HER[1] + 0.55, 0.55)),
            (1285.5, q(TH[0], TH[1], 1.35), 3),
            (1300, q(TH[0], TH[1], 1.60), 3),
            (1308.5, q(TH[0] - 0.05, TH[1] + 1.6, 4.6), 4),
            (1318.5, q(0.0, HER[1] + 9.0, 2.3), 4),
        ],
        f0=1284,
        f1=1323,
        lim=(0.75, -0.6, 0.55),
    )
    _ = act_kit.paint(
        name="S16",
        track=dict(
            blink=[
                (1284, 0.30),
                (1286, 0.10),
                (1289, 0.0),
                (1291, 0.95),
                (1292.2, 0.95),
                (1296, 0.05),
                (1305, 0.0),
                (1307, 0.80),
                (1308, 0.80),
                (1311.5, 0.0),
                (1324, 0.0),
            ],
            wide=[(1300, 0.0), (1304, 0.18), (1308, 0.0), (1312, 0.24), (1317, 0.10), (1320, 0.0)],
            squint=[(1284, 0.0), (1318, 0.0), (1323, 0.22)],
            brow_raise=[(1284, 0.0), (1303, 0.16), (1313, 0.24), (1323, 0.04)],
            brow_angle=[(1284, 0.05), (1316, 0.06), (1323, -0.10)],
            mouth=[(0, "neutral")],
            eye_glow=[(1284, 0.06), (1304, 0.10), (1310, 0.24)],
            **g,
        ),
        f0=1284,
        f1=1323,
    )

def add_steps(es: F32, ks: F32, arr: F32, n: int = 96) -> tuple[F32, F32, F32]:
    """the round steps as thirteen clean arcs (their real mesh is far too fine to read as lines)"""
    a = np.linspace(math.pi, 2 * math.pi, n + 1)
    arcs: list[F64] = []
    for k in range(STEP.n + 1):
        r = STEP.r0 + STEP.tread * k
        z = STEP.rise * (STEP.n + 1 - k)
        q = np.stack([WIN[0] + r * np.cos(a), WIN[1] + r * np.sin(a), np.full(n + 1, z)], 1)
        arcs.append(np.stack([q[:-1], q[1:]], 1))
    ls = np.concatenate(arcs).astype("f4")
    return (
        np.concatenate([es, ls]),
        np.concatenate([ks, np.zeros(len(ls), "f4")]),
        np.concatenate([arr, np.zeros((len(ls), 3), "f4")]),
    )

def build(shot: Shot) -> None:
    rig, _w, pr = rose_hall(shot)
    peel.curve_shape()
    scene_cycles(shot.scene).transparent_max_bounces = 40
    _ = perform(rig)
    eyes_of(rig)
    peel.fine_by(rig, [(1284, True), (CUT, False)])
    objs = [o for o in scene().objects if o.type == "MESH" and o.parent != rig and not o.name.startswith("MOON")]
    ground = [o for o in objs if o.name in ("SEA", "floor_nave", "floor_L", "floor_R", "SEABED")]
    fw = peel.Front((TH[0], TH[1], hand_z(PULL)), PULL + 2, a=1.25, p=0.72, kz=0.62, stages=(6.0, 6.0, 40.0, 8.0))
    fw.lets = (1399.0, 0.10)
    fw.pulse = (DROP, 4.2)
    fw.out = (1410.5, 0.09, 6.0)  # ink 6, clay 6, then the wireframe stands for a bar
    fw.wrap_all(objs, ground=ground)
    fw.air(objs)
    _ = fw.shell()
    _ = peel.LightLine(
        name="THREAD",
        pts=thread,
        f0=1284,
        f1=1422,
        r=0.0035,
        px=2.0,
        halo=8.0,
        white=lambda f: ez(f, 1340, 1356),
        level=lambda f: (
            (0.55 + 0.45 * ez(f, HOLD - 2, HOLD + 4) + 1.3 * math.exp(-max(0, f - PULL) / 7.0) * (f >= PULL))
            * (0.35 + 0.65 * ez(f, 1280, 1292))
        ),
        n=90,
    )
    up = {"col": 44.0, "aisle": 26.35, "pylon": 62.0, "lance": 5.2}

    def ax(o: bpy.types.Object) -> Point | None:
        for k, h in up.items():
            if o.name.startswith(k):
                foot = o.matrix_world.translation
                return foot.x, foot.y, h
        return None

    def near(c: F32) -> Bools:
        return (c[:, 1] > 122) & (np.abs(c[:, 0]) < 50) & (c[:, 2] > -0.2)

    with cathedral.plain_lines(objs):
        # the drawing is made from the plain pieces, chips would be scribble
        es, k_all, a_all = peel.scene_edges(
            objs=[o for o in objs if o not in ground and not o.name.startswith(("ban", "PANE", "STEP", "RAYS"))],
            near=near,
            axis=ax,
        )
    es, k_all, a_all = add_steps(es, k_all, a_all)
    ls = [
        fw.lines(es, k_all, a_all),
        fw.points(es, k_all, a_all),
        fw.strokes([p for o in objs if (p := ax(o)) and p[1] > 122]),
    ]
    for o in ls:
        for f, v in ((CUT - 1, True), (CUT, False)):
            o.hide_render = v
            _ = o.keyframe_insert("hide_render", frame=f)
    # her light: night in the hall, then the paper
    # moonlight in the shade, so that white cloth and skin part
    _ = toon.set_key(
        direction=(-0.25, -0.85, -0.45),
        key="#FFF3E4",
        shade="#8C95A8",
        rim=0.8,
        rim_col="#FFE2B0",
        level=0.74,
        line=0.9,
        frame=CUT - 1,
        sky="#AEB9D2",
        ground="#B8A084",
        amb=1.2,
    )
    if pr.src:
        for f, a, k in (
            (1284, 0.80, 0.35),
            (CUT - 1, 0.80, 0.35),
            (CUT, 0.50, 0.80),
            (1332, 0.50, 0.80),
            (1350, 1.0, 0.0),
        ):
            light_her(None, amb=a, key=k, frame=f)
        for f, v in ((CUT, 1.0), (1338, 1.0), (1352, 0.0)):
            pr.src["gain"] = v
            _ = pr.src.keyframe_insert('["gain"]', frame=f)
    # the medium picture looks back down the nave: cold shafts from high on the left model the piers behind her, dust
    # hangs in them. They are gone when the wide view returns
    lamps = (
        shaft_lamp((41, 206, 47), (12.7, 191.6, 3.2), 3.4, 9.0, 150.0, name="S16A")
        + shaft_lamp((38, 196, 50), (11.8, 176.6, 3.0), 2.6, 7.0, 130.0, name="S16B")
        + shaft_lamp((30, 172, 52), (4.0, 158.0, 0.0), 3.2, 6.0, 170.0, name="S16C")
        + shaft_lamp((44, 168, 50), (13.5, 146.0, 6.0), 3.6, 5.0, 120.0, name="S16D")
    )
    for o in lamps:
        for f, v in ((CUT - 1, False), (CUT, True)):
            o.hide_render = v
            _ = o.keyframe_insert("hide_render", frame=f)
    # haze and stone are smooth and dear, lines are sharp and cheap
    peel.spp_by([(1284, 22), (1323, 24), (1346, 32), (1360, 48)])
    cam = camera((0, 178, 3.0), lens=20.5)
    y, z = HER[1], HER[2]
    mo = dust(
        beam=None,
        box0=(-9, 150, 0.1),
        box1=(15, 207, 9),
        n=1300,
        size=(0.002, 0.008),
        lit=0.42,
        ambient=0.004,
        px=0.00022,
        pmax=0.00042,
        seed=12,
        color="#EEF2F6",
        name="MOTES16",
    )
    for f, v in ((CUT - 1, False), (CUT, True)):
        mo.hide_render = v
        _ = mo.keyframe_insert("hide_render", frame=f)
    # the lens goes up with her, a little slower than she does, so that she rises in the picture; from the moment she
    # holds the light it is as good as still
    ks: list[Framing] = []
    for f in range(1284, CUT):
        e = 1 - (1 - min(1.0, (f - 1280) / 27.0)) ** 2.3
        q = (f - 1284) / 38.0
        ks.append(
            Framing(
                f=f,
                loc=Vector((-1.74, y + 3.42, z + 1.04)).lerp(Vector((-1.60, y + 3.18, z + 1.27)), e)
                + Vector((0.02, -0.035, 0.004)) * q,
                look=Vector((0.14, y + 0.10, z + 1.12)).lerp(Vector((0.15, y + 0.13, z + 1.462)), e),
                lens=50,
            )
        )
    cam_path(cam, ks)
    # she stays; we retreat before the wave until the nave stands in lines, and come back to her when nothing else is
    # left
    cam_path(
        cam=cam,
        keys=[
            Framing(CUT, (0, 178, 3.1), (0, WIN[1], 13.6), 20.5),
            Framing(1333, (0, 177, 3.1), (0, WIN[1], 13.9), 20.5),
            Framing(1358, (0, 160, 3.0), (0, WIN[1], 18.2), 19.5),
            Framing(1378, (0, 149, 3.0), (0, WIN[1], 21.0), 18.8),
            Framing(1398, (0, 147, 3.0), (0, WIN[1], 21.0), 18.8),
            Framing(1418, (0, 160, 2.6), (0, WIN[1], 13.5), 20.2),
        ],
    )

S.run(build)
