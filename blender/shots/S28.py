from __future__ import annotations

from collections.abc import Callable
import hashlib
import inspect
import math
import os
from pathlib import Path
import time
from typing import Final, NamedTuple

from blender.lib.opus_lib import add_node, aim, box, camera, connect, new_mat, obj
from blender.lib.shot import R, Shot, ease
from blender.shots import S30, act_a, peel, petal
from blender.shots.empire_base import G
from char.lib import dyn, face, toon
from char.lib.acting import FaceTrack, FaceValue
from char.lib.anim import Actor
from char.lib.gain import Gain
from common import bl
from common.bl import lamp, lens, put, setup, tree
from common.kinds import Fingers, xyz

import bpy
from mathutils import Matrix, Quaternion, Vector
import numpy as np

S: Final[Shot] = Shot("S28", 2679, 2723, full=True, spp=96)
F0: Final[int] = 2679
F1: Final[int] = 2723
# the camera: degrees round her, distance, height, lens
PHI: Final[float] = 21.0
DIST: Final[float] = 2.12
HGT: Final[float] = 1.475
LENS: Final[float] = 100.0
LOW: Final[Vector] = Vector((-0.40, -7.0, -0.55))  # the city below
# ---------------------------------------------------------------- the face, frame by frame (see char/lib/face.py)
# the smile is a little wider than the drawer's 'smile': it has to be read on a telephone too
# she lets the breath go and looks down (2688), breathes in (2692-2700); the eyes soften first, a breath of a smile
# follows and waits; then the corners go up within six frames and arrive on the third beat (2696-2702), so that one
# sees her smile with open eyes before the lids close (2708), and out of the blink the eyes come up to the petal
MOUTH: Final[list[tuple[float, FaceValue]]] = [
    (2670, {"neutral": 1.0}),
    (2687, {"neutral": 1.0}),
    (2692, {"neutral": 0.35, "faint": 0.65}),
    (2696, {"neutral": 0.15, "faint": 0.85}),
    (2702, (10.6, 2.25, -0.60, 0.0, 0.62, 1.0)),
    (2707, (11.7, 2.85, -0.80, 0.0, 0.62, 1.0)),
    (2719, (11.4, 2.65, -0.73, 0.0, 0.62, 1.0)),
    (2725, (11.1, 2.50, -0.60, 0.0, 0.62, 1.0)),
    (2728, (11.1, 2.50, -0.60, 0.0, 0.62, 1.0)),
]
FACE: Final[FaceTrack] = {
    "mouth": MOUTH,
    "open": [(2680, 0.05), (2684, 0.12), (2690, 0.02), (2694, 0.0), (2718, 0.0), (2723, 0.07), (2728, 0.08)],
    "squint": [(2680, 0.0), (2688, 0.03), (2695, 0.24), (2704, 0.32), (2717, 0.24), (2722, 0.06), (2728, 0.04)],
    "eye_glow": [(2679, 0.20), (2696, 0.28), (2722, 0.34), (2728, 0.34)],
    "wide": [(2680, 0.0), (2715, 0.0), (2720, 0.24), (2728, 0.34)],
    "highlight_size": [(2714, 1.18), (2722, 1.38), (2728, 1.38)],
    "brow_raise": [(2678, 0.10), (2687, -0.03), (2695, 0.18), (2704, 0.12), (2714, 0.06), (2722, 0.34), (2728, 0.36)],
    "brow_angle": [(2683, 0.0), (2700, 0.18), (2728, 0.20)],
    "blush": [(2684, 0.38), (2708, 0.54), (2728, 0.54)],
    "blink": [
        (2660, 0.04),
        (2684.5, 0.05),
        (2686.5, 0.86),
        (2687.5, 0.84),
        (2691, 0.05),
        (2708.5, 0.05),
        (2712, 0.97),
        (2713.8, 1.0),
        (2719.5, 0.05),
        (2722, 0.0),
        (2728, 0.0),
    ],
    "highlight": [(2670, 1.0), (2728, 1.0)],
}

class Fall(NamedTuple):
    """A petal in the air: picture x,y at the start and at the end, frames, distance from the lens, spin."""

    x0: float
    y0: float
    x1: float
    y1: float
    f0: int
    f1: int
    dist: float
    spin: float

# the last petal of drift()
PETAL: Final[Fall] = Fall(-0.47, 1.36, -0.345, -0.05, 2703, 2731, 1.42, 1.35)

def stand(f: int) -> tuple[Vector, Vector]:
    """-> where the camera is and what it looks at. A slow walk towards her: closest when the smile is there. Hardly any
    turn: a lamp post of the balustrade stays hidden behind her head"""
    u = ease((f - F0) / (F1 - F0))
    r = DIST * (1 - 0.19 * u)
    p = math.radians(PHI + 0.5 - 0.7 * u)
    right = Vector((math.cos(p), math.sin(p), 0))
    return (
        Vector((math.sin(p) * r, -math.cos(p) * r, HGT + 0.012 * u)),
        Vector((0, -0.03, 1.540 + 0.005 * u)) - right * 0.122 * r / DIST,
    )

def lens_at(f: int) -> Matrix:
    """the camera of build(), as a matrix"""
    c, look = stand(f)
    return Matrix.Translation(xyz(c)) @ (look - c).to_track_quat("-Z", "Y").to_matrix().to_4x4()

def petal_at(f: float) -> Vector:
    """where that petal is in the world: her eyes, her head and her hand go to it"""
    g = np.random.default_rng(8)
    a0 = 0.0
    for _i in range(5):
        a0 = g.uniform(0, 6.28)
        _ = g.normal(0, 1, 3)
    x0, y0, x1, y1, f0, f1, dist, _spin = PETAL
    t = 18 / LENS
    u = (f - f0) / (f1 - f0)
    return lens_at(F0 + 30) @ Vector(
        (
            (x0 + (x1 - x0) * u + 0.085 * math.sin(u * 7.5 + a0)) * t * dist,
            (y0 + (y1 - y0) * u + 0.030 * math.cos(u * 15 + a0 * 2)) * t * 9 / 16 * dist,
            -dist,
        )
    )

def lungs(t: float) -> float:
    """how full she is: 1 full, 0 at rest. The held breath of the last stroke, let go; the small one before the smile;
    the one that catches when she sees the petal"""
    ks = (
        (2660, 0.75),
        (2680, 0.95),
        (2689.5, -0.12),
        (2693, 0.0),
        (2701, 1.0),
        (2704, 0.94),
        (2714, 0.05),
        (2717, 0.12),
        (2727, 0.95),
    )
    i = max(0, min(len(ks) - 2, sum(k[0] <= t for k in ks) - 1))
    (a, u), (b, v) = ks[i], ks[i + 1]
    x = max(0.0, min(1.0, (t - a) / (b - a)))
    return u + (v - u) * (0.5 - 0.5 * math.cos(math.pi * x))

def perform(rig: bpy.types.Object) -> Actor:
    a_all = Actor(rig)
    a_all.place((0, 0), yaw=-15.5)
    a_all.breath = (0.15, 110)
    a_all.life = 1.0

    def dr(t: float) -> float:
        return 2.2 - 6.0 * lungs(t - 1.2)  # the shoulders ride on the breath

    # the arm comes down out of the last beat: a hair up with the breath, then the elbow lets go, the hand after it,
    # the baton last; the shoulder sinks a little too far and comes back
    up = a_all.target((0.13, 0.47, -0.40), (0.55, -0.5, -0.7), (0.02, 0.57, 0.82), (-0.95, 0.12, 0.02))
    _ = a_all.arm("R", up, 2600, 2601)
    _ = a_all.hand("R", "baton", 2600, 2601)  # the baton still stands upright beside her face
    _ = a_all.arm(
        sd="R",
        fn=a_all.target((0.14, 0.47, -0.405), (0.58, -0.5, -0.66), (0.03, 0.56, 0.82), (-0.95, 0.12, 0.02)),
        start=2675,
        end=2681,
        e="sine",
    )
    _ = a_all.arm(
        sd="R",
        fn=a_all.target((0.24, 0.60, -0.56), (0.78, -0.35, -0.52), (0.20, 0.92, -0.06), (-0.50, -0.10, -0.86)),
        start=2681,
        end=2691,
        e="soft",
    )
    _ = a_all.arm("R", a_all.hang(swing=6, out=7, bend=17, twist=-6, drop=dr), 2685, 2703)
    _ = a_all.arm("L", a_all.hang(swing=2, out=6, bend=12, drop=dr), 2600, 2601)
    _ = a_all.hand("L", "elegant", 2600, 2601)
    _ = a_all.pose(2600, 2601, torso=(-2.5, 1.5, 5), face=(0, -2.5, -2))
    # the weight comes down with the arm
    _ = a_all.pose(2679, 2690.5, torso=(4.2, 1.6, 0.5), face=(5.0, -6.0, -1), up=-0.014, side=0.010)
    _ = a_all.pose(2691, 2705, torso=(-2.2, 2.4, 2), face=(-3.0, 4.5, 2), up=0.004, side=0.022, e="sine")
    _ = a_all.pose(2707, 2715, torso=(0.8, 1.6, -1), face=(2.5, 1.0, -2), up=-0.004, side=0.014, e="sine")
    # she settles on one foot, the head leans a little to the side the light goes to
    _ = a_all.pose(2714, 2726, torso=(-1.5, -1.0, -5), face=(-2.0, -3.5, -2), fwd=0.014, side=-0.004, e="sine")

    def breathing(k: float, late: float) -> Callable[[float], float]:
        return lambda t: k * lungs(t - late)

    def nod(f: float, w: float, a: float) -> Callable[[float], float]:
        return lambda t: a * math.exp(-(((t - f) / w) ** 2))

    for c, k, item in (
        ("chest.pitch", -2.5, 0),
        ("spine.pitch", -0.9, -1),
        ("neck.pitch", 1.3, 1.0),
        ("head.pitch", 1.1, 2.0),
        ("hips.up", 0.0030, -1),
    ):
        _ = a_all.ly(c, breathing(k, item), add=True)
    for f, w, a in ((2687.5, 3.6, 2.4), (2712.5, 4.2, 3.4)):
        # the head goes down with a blink and comes up out of it
        _ = a_all.ly("head.pitch", nod(f, w, a), add=True)
    _ = a_all.look(LOW, 2600, 2601, w=0.84)
    _ = a_all.look(petal_at, 2713.0, 2721.0, w=0.70)
    # the left hand has left her side before the eyes go up (2694): the wrist floats up close in front of her, the
    # fingers hang after it; at the height of her heart it turns its palm to the light and goes out under the petal
    _ = act_a.arm(
        actor=a_all,
        sd="L",
        keys=[
            act_a.Reach(f=2690, at=(0.20, 0.08, -0.92), el=(0.60, -0.66, -0.40), roll=14, flex=8, hand="elegant"),
            act_a.Reach(f=2697, at=(0.13, 0.27, -0.83), el=(0.68, -0.54, -0.46), roll=22, flex=24),
            act_a.Reach(f=2704, at=(-0.02, 0.45, -0.55), el=(0.74, -0.40, -0.54), roll=10, flex=30),
            act_a.Reach(f=2711, at=(-0.10, 0.53, -0.30), el=(0.68, -0.32, -0.66), roll=-26, flex=18),
        ],
        soft=1.8,
        start=2690,
        end=2696,
        lead=2.4,
    )
    wait: Fingers = {
        "thumb": (6, 6, 7, 8),
        "index": (20, 23, 13, 3),
        "middle": (23, 22, 12, 0),
        "ring": (20, 19, 11, 1),
        "pinky": (13, 14, 8, 6),
    }
    rise = act_a.curve(
        keys=[
            (2703, (-0.045, 0.46, -0.50)),
            (2709, (-0.105, 0.52, -0.30)),
            (2715, (-0.130, 0.60, -0.135)),
            (2721, (-0.120, 0.68, -0.035)),
            (2728, (-0.122, 0.712, 0.030)),
        ],
        soft=1.8,
    )
    _ = a_all.arm(
        sd="L",
        fn=a_all.target(
            at=rise,
            elbow=(0.62, -0.28, -0.78),
            fingers=act_a.curve(
                keys=[
                    (2703, (-0.42, 0.88, -0.20)),
                    (2710, (-0.44, 0.89, -0.05)),
                    (2718, (-0.46, 0.88, 0.10)),
                    (2726, (-0.46, 0.87, 0.14)),
                ],
                soft=1.8,
            ),
            palm=act_a.curve(
                keys=[
                    (2703, (-0.42, -0.30, 0.85)),
                    (2710, (-0.20, -0.20, 0.96)),
                    (2717, (0.0, -0.16, 0.98)),
                    (2726, (0.02, -0.15, 0.98)),
                ],
                soft=1.8,
            ),
        ),
        start=2701.5,
        end=2712.5,
        e="sine",
    )
    _ = a_all.hand("L", wait, 2707, 2718)
    return a_all

def gaze(rig: bpy.types.Object) -> FaceTrack:
    """the eyes lead and jump: from the horizon down to the city, along it in two small leaps, then, under the closing
    lids, up to the petal, and they stay on it while it falls"""
    hor, low = Vector((-0.55, -9.0, 1.25)), LOW + Vector((-0.25, 0, -1.35))
    js: list[tuple[float, Vector | Callable[[float], Vector]]] = [
        (2685.2, low),
        (2695.0, low + Vector((1.05, 0, 0.22))),
        (2703.5, low + Vector((-0.30, 0, 0.10))),
        (2712.0, petal_at),
    ]
    ks: list[tuple[int, float, float]] = []  # frame at which an eye begins to move; a leap takes two frames
    for f in range(F0 - 3, F1 + 5):
        p = hor.copy()
        for t0, q in js:
            p = p.lerp(q(f) if callable(q) else q, ease((f - t0) / (2.2 if not callable(q) else 4.0)))
        x, y = face.gaze_to(rig, p, f)
        ks.append((f, x, y))
    return {
        "gaze_x": [(f, max(-0.80, min(0.62, x))) for f, x, _y in ks],
        "gaze_y": [(f, max(-0.55, min(0.46, y))) for f, _x, y in ks],
    }

def sky_warm() -> None:
    """the same painted sky, an hour later: gold at the horizon, dusty rose above, the blue stays only at the top"""
    nt = tree(bl.world())
    bg = next(n for n in nt.nodes if n.type == "BACKGROUND")
    src = bl.fed(bg.inputs[0])
    a = G(nt)
    d = a.v("NORMALIZE", nt.nodes.new("ShaderNodeTexCoord").outputs["Generated"])
    z = a.xyz(d)[2]
    bw = nt.nodes.new("ShaderNodeRGBToBW")
    connect(nt, src, bw.inputs[0])
    lum = bw.outputs[0]
    # the light comes from the left of the picture: gold there, dusty rose to the right, a last cool blue high up
    p = math.radians(PHI - 1.2)
    ax = (math.cos(p), math.sin(p), 0)
    side = a.v("DOT_PRODUCT", d, ax, out=1)
    lr = a.ss(side, -0.20, 0.16)
    gl = a.m(
        "EXPONENT",
        a.m(
            "MULTIPLY",
            a.m(
                "POWER",
                a.m("ADD", a.m("POWER", a.m("ADD", side, 0.150), 2.0), a.m("POWER", a.m("SUBTRACT", z, 0.035), 2.0)),
                0.5,
            ),
            -17.0,
        ),
    )
    low = a.mix(lr, (0.98, 0.52, 0.22), (0.60, 0.37, 0.31))
    up = a.mix(lr, (0.70, 0.41, 0.29), (0.33, 0.28, 0.39))
    bg_ = a.mix(a.ss(z, -0.03, 0.13), low, up)
    cl = a.ss(lum, 0.30, 0.95)
    g = a.mix(a.m("MULTIPLY", cl, 0.42), bg_, a.mix(lr, (1.12, 0.70, 0.40), (0.72, 0.48, 0.42)))
    g = a.mix(a.m("MULTIPLY", gl, 0.80), g, (1.75, 1.08, 0.52))
    connect(nt, g, bg.inputs[0])

def strokes(cam: bpy.types.Object) -> None:
    """upright strokes of light far behind her, out of focus: (picture x -1..1, bottom and top in picture y, distance,
    thickness, power)"""

    m, nt, o = new_mat("strokes")
    e = add_node(nt, "ShaderNodeEmission")
    at = nt.nodes.new("ShaderNodeAttribute")
    _ = setup(at, attribute_type="OBJECT", attribute_name="pw")
    put(e.inputs[0], (1.0, 0.80, 0.52, 1))
    connect(nt, at.outputs["Fac"], e.inputs[1])
    connect(nt, e.outputs[0], o.inputs["Surface"])
    S.scene.frame_set(F0)
    ms = cam.matrix_world.copy()
    t = 18 / lens(cam).lens
    for i, (x, y0, y1, dist, w, pw) in enumerate(
        (
            (-0.78, -0.04, 1.40, 30, 0.17, 3.4),
            (-0.46, 0.10, 1.02, 58, 0.24, 2.6),
            (-0.20, 0.06, 0.66, 95, 0.30, 1.9),
            (0.80, 0.05, 0.86, 70, 0.24, 1.2),
        )
    ):
        a = ms @ Vector((x * t * dist, y0 * t * 9 / 16 * dist, -dist))
        b = ms @ Vector((x * t * dist, y1 * t * 9 / 16 * dist, -dist))
        h = b.z - a.z
        q = box(f"stroke{i}", (w, w, h), m, origin="bottom")
        q.location = (a.x, a.y, a.z)
        q["pw"] = float(pw)
        q.visible_diffuse = False
        q.visible_glossy = False
        q.visible_shadow = False

def drift(cam: bpy.types.Object) -> None:
    """petals in the air behind and beside her; the last one is the petal of S29: her eyes find it"""
    m = petal.toon_mat()
    t = 18 / lens(cam).lens
    g = np.random.default_rng(8)
    S.scene.frame_set(F0 + 30)
    ms = cam.matrix_world.copy()
    me = petal.mesh()
    me.materials.append(m)
    ps = [
        Fall(-0.90, 0.52, -0.62, -0.55, 2665, 2742, 3.6, 2.0),
        Fall(-0.30, 1.25, -0.16, -0.30, 2676, 2752, 5.2, -1.6),
        Fall(-0.62, 1.30, -0.50, -0.10, 2690, 2750, 6.5, 1.2),
        Fall(0.93, 1.15, 0.80, -0.20, 2670, 2740, 4.6, 1.8),
        PETAL,
    ]
    for i, (x0, y0, x1, y1, f0, f1, dist, sp) in enumerate(ps):
        o = obj(f"drift{i}", me)
        o.rotation_mode = "QUATERNION"
        prev: Quaternion | None = None
        a0 = g.uniform(0, 6.28)
        ax = Vector(g.normal(0, 1, 3).tolist()).normalized()
        for f in range(F0 - 2, F1 + 3):
            u = (f - f0) / (f1 - f0)
            s_ = 0.085 * math.sin(u * 7.5 + a0)
            x = x0 + (x1 - x0) * u + s_
            y = y0 + (y1 - y0) * u + 0.030 * math.cos(u * 15 + a0 * 2)
            o.location = ms @ Vector((x * t * dist, y * t * 9 / 16 * dist, -dist))
            q = (
                ms.to_quaternion()
                @ Quaternion((0, 0, 1), a0 + sp * u * 2.2)
                @ Quaternion((1, 0, 0), 1.05 * math.cos(u * 7.5 + a0) + 0.3)
                @ Quaternion(ax, 0.5 * u * sp)
            )
            if prev and prev.dot(q) < 0:
                q.negate()
            prev = q.copy()
            o.rotation_quaternion = q
            _ = o.keyframe_insert("location", frame=f)
            _ = o.keyframe_insert("rotation_quaternion", frame=f)

def face_once(tr: FaceTrack, px: int) -> str:
    """paint the 50 states of the face once; other render processes wait for the finished folder"""
    k = hashlib.md5((repr(tr) + str(px) + inspect.getsource(face)).encode()).hexdigest()[:10]
    d = f"{R}/shots/_cache/S28_face_{k}"
    ok = d + "/done"
    lock = d + ".lock"
    os.makedirs(R + "/shots/_cache", exist_ok=True)
    while not os.path.exists(ok):
        try:
            os.close(os.open(lock, os.O_CREAT | os.O_EXCL))
        except FileExistsError:
            if time.time() - os.path.getmtime(lock) > 240:
                os.remove(lock)
            time.sleep(1.0)
            continue
        try:
            _ = face.bake_face(tr, F0 - 2, F1 + 3, d, px=px)
            _ = Path(ok).write_text("ok")
        finally:
            os.remove(lock)
    return d

def build(shot: Shot) -> None:
    h = S30.city()
    rig = shot.cast()
    _ = toon.set_key(
        direction=(-0.16, 0.80, -0.44),
        key="#FFF1DE",
        shade="#C6AABD",
        rim=0.9,
        rim_col="#FFCB86",
        level=1.0,
        line=0.72,
        soft=0.010,
        sky="#B0B9DD",
        ground="#F0C090",
        amb=1.6,
    )
    a = perform(rig)
    _ = a.bake(F0 - 60, F1 + 4)
    g = gaze(rig)
    w = dyn.mix(
        (F0 - 70, dyn.sea_breeze((1, 0.28, 0), k=1.15)),
        (F0 + 8, dyn.sea_breeze((1, 0.28, 0), k=0.8)),
        (F0 + 34, dyn.calm((1, 0.3, 0), k=0.8)),
    )
    _ = dyn.bake(
        rig=rig,
        f0=F0 - 2,
        f1=F1 + 3,
        wind=w,
        preroll=60,
        gain={"cravat": Gain(wind=0.12, grav=3.0, damp=2.0), "jabot": Gain(wind=0.4), "capelet": Gain(wind=0.7)},
    )
    _ = peel.light_baton(rig, "R", paper=1.0)
    hq = "--render" in shot.args or "--hq" in shot.args
    d = face_once({**FACE, **g}, 4096 if hq else 2048)
    _ = face.apply_face(bl.find(bpy.data.objects, "head"), d)
    _ = face.see_through(amount=0.10)  # faint, or the tail of her lashes runs on over the side lock like a stray line
    sky_warm()
    lamp(h.sun).color = (1.0, 0.62, 0.30)
    cam = camera((0, -3, 1.5), look=(0, 0, 1.5), lens=LENS, clip=2e5)
    lens(cam).clip_start = 0.05
    prev: Quaternion | None = None
    for f in range(F0 - 2, F1 + 3):
        cam.location, look = stand(f)
        q = aim(cam, look, 0.0)
        if prev and prev.dot(q) < 0:
            q.negate()
            cam.rotation_quaternion = q
        prev = q.copy()
        _ = cam.keyframe_insert("location", frame=f)
        _ = cam.keyframe_insert("rotation_quaternion", frame=f)
    d = lens(cam).dof
    d.use_dof = True
    d.aperture_fstop = 1.8
    for f in range(F0 - 2, F1 + 3, 3):
        shot.scene.frame_set(f)
        e = a.point(f, "head", (0.034, -0.082, 1.572))
        d.focus_distance = (e - cam.location).dot(cam.matrix_world.to_quaternion() @ Vector((0, 0, -1)))
        _ = d.keyframe_insert("focus_distance", frame=f)
    strokes(cam)
    drift(cam)

if __name__ == "__main__":
    S.run(build)
