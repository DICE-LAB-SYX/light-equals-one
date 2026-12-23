from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import hashlib
import inspect
import math
import os
from pathlib import Path
import time
from typing import Final, final

from blender.lib.shot import Shot
from blender.shots import act_a, peel, petal, pull
from char.lib import anim, dyn, face, facedraw, toon
from char.lib.acting import FaceTrack, FaceValue, Sway
from char.lib.anim import Actor
from char.modules import hands_geo
from common import bl
from common.bl import mesh, scene
from common.kinds import Fingers, xyz
from common.paths import ROOT
from common.say import say

import bpy
from mathutils import Matrix, Quaternion, Vector
from mathutils.bvhtree import BVHTree

R: Final[str] = ROOT

FC: Final[int] = 2769  # the petal touches
# height of the middle of the petal over the 18 mm plane of Actor.palm: with this number its belly lies on the skin of
# hands.py
LAND: Final[float] = -0.0047

def meet(t: float) -> float:
    """the hand that waits: it lies a little deep, comes up to meet the petal, gives way when it is touched, comes
    back and rests. -> up (arm lengths)"""
    e = anim.ease
    x = t - FC
    return (
        -0.0190 * (1 - e((t - (FC - 36)) / 31.0, "sine"))
        - (0.0076 * (1 - math.exp(-x / 1.3)) * (0.30 + 0.70 * math.exp(-x / 5.5)) if x > 0 else 0.0)
        + 0.0016 * math.sin((t - FC) * 0.115) * e(-x / 12.0 if x < 0 else x / 30.0)
    )

def perform(rig: bpy.types.Object) -> Actor:
    a = Actor(rig)
    a.place((0, 0), yaw=0)
    a.breath = (0.8, 96)
    # the open hand under a lens that shows ten centimetres is held still until the petal lies in it
    a.life = lambda t: 0.04 + 0.96 * anim.ease((t - FC - 18) / 22.0)
    _ = a.hold_petal(FC - 86, FC - 54, sd="L", height=0.02, gather=False)
    _ = a.arm(
        sd="L",
        fn=a.target(
            at=lambda t: (-0.22, 0.66 + 0.25 * (meet(t) + 0.0098), -0.11 + meet(t)),
            elbow=(0.60, -0.25, -0.80),
            fingers=lambda t: (-0.46, 0.86, 0.10 + 2.2 * meet(t) + 0.012),
            palm=(0.0, -0.16, 0.98),
        ),
        start=FC - 60,
        end=FC - 50,
        e="io",
    )
    wait: Fingers = {
        "thumb": (6, 6, 7, 4),
        "index": (22, 25, 14, 2),
        "middle": (24, 23, 12, 0),
        "ring": (21, 20, 11, 1),
        "pinky": (15, 14, 8, 5),
    }
    reach: Fingers = {
        "thumb": (4, 4, 5, 6),
        "index": (12, 15, 8, 3),
        "middle": (13, 12, 7, 0),
        "ring": (10, 9, 5, 1),
        "pinky": (4, 4, 3, 7),
    }
    touched: Fingers = {
        "thumb": (5, 5, 6, 7),
        "index": (20, 22, 12, 2),
        "middle": (21, 20, 11, 0),
        "ring": (18, 16, 9, 1),
        "pinky": (12, 11, 6, 5),
    }
    # the hand answers: the fingers rise a little round it
    round_it: Fingers = {
        "thumb": (5, 5, 6, 9),
        "index": (27, 29, 16, 2),
        "middle": (28, 26, 14, 0),
        "ring": (25, 22, 12, 1),
        "pinky": (17, 15, 8, 5),
    }
    # little finger almost straight: curled up, its tip points at the lens and looks like a cut
    _ = a.hand("L", wait, FC - 62, FC - 54)
    _ = a.hand("L", reach, FC - 31, FC - 7, "sine")  # the finger tips go to meet it, one after the other
    _ = a.hand("L", touched, FC + 1, FC + 8, "soft")
    _ = a.hand("L", round_it, FC + 7, FC + 26, "io")
    _ = a.arm("R", a.hang(swing=5, out=7, bend=15, twist=-6), FC - 88, FC - 52)
    _ = a.hand("R", "baton", FC - 90, FC - 70)
    return a

# 2787: her eyes leave the petal just before the picture reaches her face ; 2799: she looks at us, as long as the
# pull-back lingers
UP0: Final[int] = FC + 18
UP1: Final[int] = FC + 30

def leave(actor: Actor, cam_at: Callable[[float], Vector]) -> None:
    """from the petal to the lens: eyes (see face), then the head, a breath that lifts the breast, then the hand
    follows and holds it up to us"""
    _ = actor.look(lambda t: cam_at(t) + Vector((0, 0, LIFT * pull.dist(max(t, FC + 6)))), UP0 + 1, UP1 + 1, w=0.97)
    _ = actor.pose(UP0 - 8, UP0 + 2, torso=(3.5, 0, 0), up=-0.004, e="sine")
    _ = actor.pose(UP0 + 1, UP1 - 1, torso=(-6, 1, 2), up=0.006, side=0.010)
    # GIVES: a small reverence, as conductors have it when they turn round. The petal does not leave the open hand
    # the body gets ready for the bow only when the petal has lain still for half a second: any earlier and it shakes
    # the hand under the lens
    actor.flow = lambda t: anim.ease((t - FC - 12) / 11.0)
    # the baton stays outside, clear of the skirt, all the way
    _ = act_a.arm(
        actor=actor,
        sd="R",
        keys=[
            act_a.Reach(f=2784, at=(0.24, 0.08, -0.94), el=(0.50, -0.74, -0.45), roll=-78, flex=-14, dev=-4),
            act_a.Reach(f=2791, at=(0.34, 0.20, -0.86), el=(0.58, -0.66, -0.46), roll=-72, flex=-10, dev=-6),
            act_a.Reach(f=2798, at=(0.62, 0.36, -0.60), el=(0.46, -0.56, -0.70), roll=-44, flex=-4, dev=-10),
            act_a.Reach(f=2806.5, at=(0.70, 0.30, -0.40), el=(0.50, -0.62, -0.60), roll=-18, flex=4, dev=-14),
            act_a.Reach(f=2822, at=(0.66, 0.20, -0.50), el=(0.50, -0.66, -0.56), roll=-12, flex=0, dev=-16),
        ],
        soft=1.5,
        start=2784,
        end=2791,
        lead=2.6,
    )
    g, y = actor.stand("R", Vector((0, 0, 0)), 0, -0.010, -0.20, toe=24.0)
    actor.step("R", 2794.0, 2803.5, g, y, h=0.030, pitch=30)
    _ = actor.sway(
        [
            Sway(f=2792),
            Sway(
                f=2804.5,
                go=2794,
                side=0.036,
                fwd=0.030,
                up=-0.055,
                hips=(8, -4, 5),
                torso=(13, -2, -3),
                face=(-4, 2, -2),
                late=1,
            ),
            Sway(
                f=2816,
                go=2805,
                side=0.030,
                fwd=0.018,
                up=-0.020,
                hips=(0, -4, 6),
                torso=(-6, 1, 2),
                face=(-3, 3, -3),
                late=-1,
            ),
        ]
    )
    # upright with her, not with her chest: however she bows, the palm stays level and the petal lies in it
    _ = actor.arm(
        sd="L",
        fn=actor.target(
            at=act_a.curve(
                keys=[
                    (UP0 + 2, (-0.22, 0.66, -0.07)),
                    (UP1, (-0.17, 0.73, 0.05)),
                    (2805, (-0.11, 0.78, 0.00)),
                    (2815, (-0.08, 0.75, 0.30)),
                    (2828, (-0.09, 0.73, 0.36)),
                ],
                soft=1.6,
            ),
            elbow=(0.62, -0.25, -0.78),
            fingers=(-0.30, 0.945, 0.09),
            palm=(-0.03, -0.09, 0.995),
            space="body",
        ),
        start=UP0 + 1,
        end=UP0 + 8,
        e="io",
    )

# her head turns up a little past the lens, so that seen from above we look into her face and not onto her fringe
LIFT: Final[float] = 0.32
# the frames in which her face is in the picture
FACE0: Final[int] = 2786
FACE1: Final[int] = 2826

def _angles(v: Vector) -> tuple[float, float]:
    """how far the eyes turn towards a point in the space of her head, 1: as far as they can"""
    return (
        math.degrees(math.atan2(v.x, -v.y)) / 26,
        math.degrees(math.atan2(v.z, math.hypot(v.x, v.y))) / 18,
    )

def expression(actor: Actor, cam_at: Callable[[float], Vector], px: int = 1024) -> None:
    """what is left of the smile of S28, given to us: the eyes are on the lens while the head still comes up. Her head
    is only 200 pixels wide here, so the mouth is drawn like in a small
    figure, one broader dark arc. Pictures are painted once, all render processes share them"""
    x: list[tuple[float, FaceValue]] = []
    ys: list[tuple[float, FaceValue]] = []
    for f in range(FACE0, FACE1 + 1):
        _turns, c = actor.solve(float(f))
        _, y = c.root
        q = anim.rot(0, 0, y) @ c["head"][0]
        d = q.inverted() @ (cam_at(f) - actor.point(float(f), "head", (0, -0.05, facedraw.EYE_Z)))
        e_ = actor.palm(float(f), "L", fast=True) - actor.point(float(f), "head", (0, -0.05, facedraw.EYE_Z))
        e_ = q.inverted() @ e_
        k_ = anim.ease((f - UP0 + 0.5) / 3.0, "soft")
        (x0, y0), (x1, y1) = _angles(e_), _angles(d)
        x.append((f, round(max(-0.6, min(0.6, x0 + (x1 - x0) * k_)), 3)))
        ys.append((f, round(max(-0.62, min(0.75, y0 + (y1 - y0) * k_)), 3)))
    tr: FaceTrack = {
        "mouth": [
            (FACE0, (11.0, 2.3, -0.5, 0.9, 0.68, 1.0)),
            (UP0 + 3, (11.0, 2.3, -0.5, 0.9, 0.68, 1.0)),
            (UP1 + 1, (12.2, 3.3, -0.65, 1.30, 0.70, 1.0)),
        ],
        "brow_raise": [(FACE0, 0.05), (UP0, 0.05), (UP0 + 5, 0.30), (FACE1, 0.20)],
        "brow_angle": [(FACE0, 0.16)],
        "blush": [(FACE0, 0.5)],
        "squint": [(FACE0, 0.12), (UP0 + 4, 0.10), (UP1 + 2, 0.30)],
        "blink": [(FACE0, 0.22), (UP0 - 1.5, 0.25), (UP0 + 0.3, 0.92), (UP0 + 3.5, 0.04), (FACE1, 0.0)],
        "gaze_x": x,
        "gaze_y": ys,
    }
    say("LENS from her face: gaze", x[::8], ys[::8])
    k = hashlib.md5((repr(tr) + str(px) + inspect.getsource(face)).encode()).hexdigest()[:10]
    d = f"{R}/shots/_cache/S30_face_{k}"
    ok, lock = d + "/done", d + ".lock"
    os.makedirs(R + "/shots/_cache", exist_ok=True)
    while not os.path.exists(ok):
        try:
            os.close(os.open(lock, os.O_CREAT | os.O_EXCL))
        except FileExistsError:
            try:
                if time.time() - os.path.getmtime(lock) > 240:
                    os.remove(lock)
            except OSError:
                pass
            time.sleep(1.0)
            continue
        try:
            _ = face.bake_face(tr, FACE0, FACE1, d, px=px)
            _ = Path(ok).write_text("ok")
        finally:
            os.remove(lock)
    _ = face.apply_face(bl.find(bpy.data.objects, "head"), d)
    _ = face.see_through(amount=0.45)

def palm_frame(actor: Actor, t: float) -> Matrix:
    """world matrix of the left hand at frame t"""
    _turns, c = actor.solve(float(t))
    r, y = c.root
    qs, h = c["hand.L"]
    q = anim.rot(0, 0, y)
    return Matrix.Translation(xyz(r + q @ h)) @ (q @ qs).to_matrix().to_4x4()

def mixc(a: str, b: str, t: float) -> str:
    a, b = a.lstrip("#"), b.lstrip("#")
    return "#" + "".join(f"{round(int(a[i : i + 2], 16) * (1 - t) + int(b[i : i + 2], 16) * t):02X}" for i in (0, 2, 4))

def set_light(frame: int | None = None, k: float = 0.0) -> None:
    """k 0: steep soft light of the macro (the shadow comes in from the side), 1: the low sun of the pull-back"""
    a, b = Vector((0.46, 0.30, -0.86)), Vector((0.72, 0.40, -0.52))
    _ = toon.set_key(
        direction=a.lerp(b, k),
        key="#FFF1DC",
        shade=mixc("#F4DDD2", "#D2A79C", k),
        rim=0.45 + 0.1 * k,
        rim_col="#FFD9A0",
        level=1.0,
        line=0.27 + 0.73 * k,
        soft=0.016,
        frame=frame,
    )

@final
class Skin:
    """the drawn skin of her left palm, measured round the touch (whatever hand and pose the model has) in the space
    of the hand bone, so that the petal lies ON it: it rests on its belly while it
    rocks and while the fingers rise, and never dips into the hand. Baked for its own few frames first, so every
    render process gets the same answer"""

    def __init__(self, actor: Actor, me: bpy.types.Mesh, rest: Quaternion, gap: float = 0.00012) -> None:
        sc = scene()
        old = sc.frame_current
        self.actor: Actor = actor
        self.gap: float = gap
        # frame -> her skin then
        self.trees: list[tuple[int, BVHTree]] = []
        self.pts: list[Vector] = [v.co.copy() for v in list(me.vertices)[::31]]
        hs = palm_frame(actor, FC)
        self.up: Vector = hs.to_3x3().inverted() @ (rest @ Vector((0, 0, 1)))
        self.last: float | None = None
        if not (h := bl.find(bpy.data.objects, "hand_L")):
            return
        _ = actor.bake(FC - 1, FC + 22)
        for f in (FC, FC + 5, FC + 10, FC + 18):
            sc.frame_set(f)
            ev = h.evaluated_get(bpy.context.evaluated_depsgraph_get())
            if (m := ev.to_mesh()) is None:
                raise RuntimeError(f"{h.name} has no mesh on frame {f}")
            w = palm_frame(actor, f).inverted() @ ev.matrix_world
            vs = [xyz(w @ v.co) for v in m.vertices]
            # material 0 is skin, the rest is the ink hull
            skin = [tuple(p.vertices) for p in m.polygons if p.material_index == 0]
            self.trees.append((f, BVHTree.FromPolygons(vs, skin)))
            ev.to_mesh_clear()
        sc.frame_set(old)

    def room(self, f: int, p: Vector, q: Quaternion) -> float | None:
        """smallest distance between petal and skin along the upright of the palm (negative: it is inside)"""
        mi = palm_frame(self.actor, f).inverted()
        low: float | None = None
        near = sorted(self.trees, key=lambda t: abs(t[0] - f))[: 2 if FC < f < FC + 18 else 1]
        for v in self.pts:
            w = mi @ (p + q @ v)
            for _, t in near:
                h = t.ray_cast(w + self.up * 0.03, -self.up, 0.12)
                if h[0] is not None:
                    c = (w - h[0]).dot(self.up)
                    low = c if low is None else min(low, c)
        return low

    def lay(self, f: int, p: Vector, q: Quaternion, hop: float = 0.0) -> Vector:
        """-> where the petal really is at frame f: resting after the touch, only kept out of the hand before it"""
        if not self.trees:
            return p
        if f > FC + 34 and self.last is not None:
            d = self.last
        else:
            low = self.room(f, p, q)
            if low is None or (f < FC and low > self.gap):
                return p
            d = self.gap + hop - low
            self.last = d if f >= FC else None
        return p + palm_frame(self.actor, f).to_3x3() @ self.up * d

@final
@dataclass(slots=True, frozen=True)
class Stage:
    """palm: where the petal lies when it has landed, target(f): where it is while she lifts it"""

    palm: Vector
    petal: bpy.types.Object
    target: Callable[[float], Vector]

def stage(shot: Shot, f0: int, f1: int) -> Stage:
    rig = shot.cast()
    a = perform(rig)
    contact = a.palm(FC, "L", lift=LAND)

    def cam_at(t: float) -> Vector:
        return contact + pull.axis(t) * pull.dist(max(t, FC + 6))

    leave(a, cam_at)
    h0 = palm_frame(a, FC)
    me = petal.mesh()
    skin = Skin(a, me, rest_quat(h0))
    nominal = contact.copy()
    contact = skin.lay(FC, contact, rest_quat(h0))
    off = h0.to_3x3().inverted() @ (contact - nominal)
    say(f"PETAL lies {(contact - nominal).length * 1000:.2f} mm from the first guess")
    if f1 >= FACE0 and f0 <= FACE1:
        expression(a, cam_at)
    e = min(f1, 2850)
    _ = a.bake(f0 - 2, e + 2)
    _ = dyn.bake(rig, f0 - 1, e + 1, wind=dyn.calm((-0.25, 1, 0), k=0.9), preroll=40)
    q = Quaternion((1, 0, 0), math.radians(pull.tilt(2724))) @ Quaternion((0, 0, 1), pull.roll(2724))
    fr = petal.fall(
        contact=contact,
        f0=2723,
        fc=FC,
        rest=rest_quat(h0),
        axis=q @ Vector((0, 0, 1)),
        right=q @ Vector((1, 0, 0)),
        up=q @ Vector((0, 1, 0)),
    )
    ob = bpy.data.objects.new("petal", me)
    scene().collection.objects.link(ob)
    mesh(ob).materials.append(petal.toon_mat())
    _ = petal.light(ob)
    petal.shade_palm()
    ob.rotation_mode = "QUATERNION"
    prev: Quaternion | None = None
    p: Vector
    q: Quaternion
    for f in range(f0 - 1, e + 3):
        if f < FC:
            p, q = fr(f)
            p = skin.lay(f, p, q) if f > FC - 8 else p
        else:
            m = palm_frame(a, f) @ h0.inverted()
            p0, q0 = petal.settle(contact, rest_quat(h0), f - FC)
            x = m @ Matrix.Translation(xyz(p0)) @ q0.to_matrix().to_4x4()
            p, q = x.to_translation(), x.to_quaternion()
            p = skin.lay(f, p, q, hop=(p0 - contact).length)
        if prev and prev.dot(q) < 0:
            q.negate()
        prev = q.copy()
        ob.location = p
        ob.rotation_quaternion = q
        _ = ob.keyframe_insert("location", frame=f)
        _ = ob.keyframe_insert("rotation_quaternion", frame=f)
    _ = peel.light_baton(rig, "R")
    for f in (f0 - 1, FC, FC + 34):
        set_light(f, pull.ss(FC, FC + 34, f))
    return Stage(
        palm=contact,
        petal=ob,
        target=lambda f: a.palm(f, "L", lift=LAND) + palm_frame(a, f).to_3x3() @ off,
    )

def rest_quat(h: Matrix) -> Quaternion:
    """how the petal lies in the hand: belly on the palm, tip across the fingers"""
    n = (h.to_3x3() @ Vector(hands_geo.PALM)).normalized()
    up = n if n.z > 0 else -n
    f = h.to_3x3() @ Vector(hands_geo.FDIR)
    f = (f - up * f.dot(up)).normalized()
    s = bl.cross(up, f)
    a = math.radians(38)
    y = f * math.cos(a) + s * math.sin(a)
    x = bl.cross(y, up)
    return Matrix((xyz(x), xyz(y), xyz(up))).transposed().to_quaternion()
