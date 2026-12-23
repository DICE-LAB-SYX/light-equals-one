from __future__ import annotations

from collections.abc import Callable, Collection, Iterable, Sequence
import hashlib
import inspect
import math
import os
from typing import Final, NamedTuple, final

from blender.lib import opus_lib
from blender.lib.opus_lib import add_node, aim, camera, connect, lin, new_mat, obj, spot, world
from blender.lib.shot import R, Shot
from blender.shots import S07 as P7, cathedral, lod, water_fx
from blender.shots.cathedral import ARISE, BAY, SPR, W, materials, row
from blender.shots.once import once
from blender.shots.sea import Footfall
from char.lib import anim, dyn, gait, toon
from char.lib.anim import Actor
from char.lib.dyn import Air
from common import bl
from common.bl import material_cycles, mesh, put, skeleton
from common.kinds import F32, F64, Bools, Floats, Point, Vec, xyz
from common.say import say

import bmesh
import bpy
from mathutils import Vector
import numpy as np

CUT: Final[list[int]] = [744, 752, 761, 766, 778, 783, 789]
S: Final[Shot] = Shot(
    id="S08", f0=744, f1=788, spp=48, vol_bounces=0, bounces=4, mblur="--nomb" not in opus_lib.args(), shutter=0.32
)
# ----------------------------------------------------------------
# performance: she simply walks on; the right hand comes up out of the picture and is there when the last cut needs it
HAND: Final[Point] = (0.06, 0.60, -0.18)  # out, forward, up from the shoulder in arm lengths

def grip_axes() -> tuple[Point, Point]:
    d = np.array((0.0, 0.10, 1.0))
    d /= np.linalg.norm(d)
    q = np.array((-0.92, -0.38, 0.0))
    q -= d * float(q.dot(d))
    q /= np.linalg.norm(q)
    return xyz(0.82 * d - 0.57 * np.cross(d, q)), xyz(q)  # the stroke stands upright in her fist

def act(actor: Actor) -> None:
    _ = actor.walk(
        path=[(0, P7.her_y(699)), (0, P7.her_y(699 + 11.25 * 10))],
        start=699,
        end=699 + 11.25 * 10,
        first="R",
        run_in=True,
        stop=False,
    )
    f, q = grip_axes()
    _ = actor.arm("R", actor.target(HAND, elbow=(0.5, -0.7, -0.6), fingers=f, palm=q, space="body"), 768, 780, "io")
    _ = actor.hand("R", "open", 766, 774)
    # still open at the cut (783), then the fingers close one after the other
    _ = actor.hand("R", "stroke", 778.8, 784.4, "soft")

def wind() -> Air:
    base = dyn.sea_breeze((0.12, -1, 0.04), k=1.0)

    def w(t: float, xs: F64) -> F64:
        f = t * 24
        a = base(t, xs)
        for k, g, sd in ((764, 0.35, 0.3), (773.5, 1.5, 1.0), (778.5, 1.1, -1.0)):
            u = f - k
            if 0 < u < 22:
                a = a + np.array([sd * 9.0, -7.0, 2.2]) * (g * (1 - math.exp(-u / 1.2)) * math.exp(-u / 4.0))
        return a

    return w

def her(shot: Shot) -> tuple[bpy.types.Object, Actor]:
    d = R + "/shots/_cache/S08"
    os.makedirs(d, exist_ok=True)
    rig = shot.cast()
    a = anim.Actor(rig)
    act(a)
    src = os.path.getmtime(R + ("/char/proxy.blend" if shot.proxy else "/char/claude.blend"))
    own = repr(HAND) + "".join(map(inspect.getsource, (grip_axes, act, wind)))
    h = hashlib.md5((own + str(int(src)) + anim.version()).encode()).hexdigest()[:8]
    p = f"{d}/her_{h}.blend"

    def bake() -> None:
        _ = a.bake(702, 793)
        _ = dyn.bake(rig, 742, 792, wind=wind(), gain=gait.CLOTH, preroll=38)

    with once(p):
        P7.remembered(rig, p, "--rebake" in shot.args, "HER_S08", bake)
    return rig, a

# ---------------------------------------------------------------- helpers
def cut_keys(o: bl.Animated, cuts: Collection[int]) -> None:
    """the key just before every cut is held, so that no blur runs across it (the shutter opens on the frame)"""
    for fc in bl.fcurves(o):
        for k in fc.keyframe_points:
            k.interpolation = "CONSTANT" if any(0 < c_ - k.co[0] < 0.5 for c_ in cuts) else "LINEAR"

def fr(a: int, b: int) -> list[float]:
    return [*range(a, b), b - 0.08]  # the camera path of a cut runs on through the open shutter of its last frame

def only(objs: Iterable[bpy.types.Object], a: int, b: int) -> None:
    for o in objs:
        for f, v in ((0, True), (a, False), (b, True)):
            o.hide_render = v
            _ = o.keyframe_insert("hide_render", frame=f)

def key_all(
    o: bpy.types.Object,
    frames: Iterable[float],
    fn: Callable[[bpy.types.Object, float], None],
    paths: Sequence[str],
) -> None:
    for f in frames:
        fn(o, f)
        for p in paths:
            _ = o.keyframe_insert(p, frame=f)

@final
class Cam:
    def __init__(self) -> None:
        self.c: bpy.types.Object = camera((0, 0, 0), rot=(0, 0, 0), fstop=2.8, focus=2)
        self.c.rotation_mode = "QUATERNION"

    def at(
        self, f: float, loc: Vec, look: Vec, lens: float, fstop: float = 2.8, focus: Vec = (), roll: float = 0.0
    ) -> None:
        """focus: the place that is sharp, by itself the one she looks at"""
        c = self.c
        data = bl.lens(c)
        c.location = xyz(loc)
        _ = aim(c, look, math.radians(roll))
        data.lens = lens
        data.dof.aperture_fstop = fstop
        data.dof.focus_distance = (Vector(xyz(focus if len(focus) else look)) - Vector(xyz(loc))).length
        for p in ("location", "rotation_quaternion"):
            _ = c.keyframe_insert(p, frame=f)
        _ = data.keyframe_insert("lens", frame=f)
        for p in ("aperture_fstop", "focus_distance"):
            _ = data.dof.keyframe_insert(p, frame=f)

    def done(self) -> None:
        cut_keys(self.c, CUT)
        cut_keys(bl.lens(self.c), CUT)

def posed(name: str, f: float) -> tuple[bpy.types.Object, F32]:
    """a part of her at frame f, and its points in its own space"""
    bl.scene().frame_set(int(f), subframe=f - int(f))
    o = bpy.data.objects[name].evaluated_get(bpy.context.evaluated_depsgraph_get())
    co: F32 = np.empty(len(mesh(o).vertices) * 3, np.float32)
    bl.read(mesh(o).vertices, "co", co)
    return o, co.reshape(-1, 3)

def point_of(name: str, f: float) -> Vector:
    """world centre of a body part at frame f, as posed"""
    o, co = posed(name, f)
    return o.matrix_world @ Vector(xyz(co.mean(0)))

class Sole(NamedTuple):
    """a part of the sole on the water: middle (across, along), half axes, moment in which it arrives"""

    middle: tuple[float, float]
    half: tuple[float, float]
    t: float

def sole_hits(name: str, f0: Vector, a: int = 766, b: int = 770, film: float = 0.002) -> tuple[Sole, Sole]:
    """where and when the sole meets the water, for the ball of the foot and for the heel: middle and half axes, moment
    in which it is `film` metres above the lowest place it reaches, seen from f0. Read from her animation between the
    cut a and the frame b in which she stands flat, so it stays right when the walk changes"""

    def world_points(f: float) -> Floats:
        o, co = posed(name, f)
        return co @ np.array(o.matrix_world.to_3x3()).T + np.array(o.matrix_world.translation)

    _ = world_points(a)
    ws = world_points(b)
    t = np.arange(a, b + 0.01, 0.25)
    zs = np.array([world_points(float(f))[:, 2] for f in t])
    low = ws[:, 2] < ws[:, 2].min() + 0.010
    y = np.sort(ws[low, 1])
    g = np.argmax(np.diff(y))
    cut = (y[g] + y[g + 1]) / 2 if np.diff(y).max() > 0.012 else y.min() + 0.30 * np.ptp(y)

    def part(q: Bools) -> Sole:
        lo, hi = ws[q, :2].min(0), ws[q, :2].max(0)
        z = zs[:, q].min(1)
        z = z - z.min()
        k = int(np.argmax(z < film))
        say("SOLE mm above the water, every quarter frame from", a, *(f"{v * 1000:.1f}" for v in z))
        mx, my = (lo + hi) / 2 - np.array([f0.x, f0.y])
        hx, hy = np.maximum((hi - lo) / 2, 0.02)
        return Sole(
            middle=(float(mx), float(my)),
            half=(float(hx), float(hy)),
            t=float(t[0] if k == 0 else t[k - 1] + 0.25 * (z[k - 1] - film) / (z[k - 1] - z[k])),
        )

    ball, heel = part(low & (ws[:, 1] > cut)), part(low & (ws[:, 1] <= cut))
    say("SOLE ball, heel", ball, heel)
    return ball, heel

def build(shot: Shot) -> None:
    sc = shot.scene
    sc.render.motion_blur_position = "START"
    rig, a = her(shot)
    m_ = materials()
    cam = Cam()
    lod.hide(743, 766)  # she is in the picture only from the fourth cut on
    # the cathedral stands; only what the details need still moves
    t8 = cathedral.Timeline.standing(-9000.0)
    t8.arc[8] = 761.5
    sc.frame_start = 744
    c = cathedral.raise_cathedral(t8, wind_from=744)
    _ = cathedral.light_drop1()
    _ = cathedral.haze_drop1()
    c.sea["swell"] = 0.35
    _ = world("#1c120e", 0.35)
    # ---- 1  744 the foot
    k = 8
    col = c.col[(1, k)]
    x0, y0 = W / 2, row(k)

    def foot(o: bpy.types.Object, f: float) -> None:
        t = f - 744
        o.location = (
            x0,
            y0,
            cathedral.Z0_
            + (
                1.55 * max(0.0, 1 - (t + 4) / 4.6) ** 0.55
                if t < 0.6
                else -0.085 * math.exp(-(t - 0.6) / 1.8) * math.cos((t - 0.6) * 1.3)
            ),
        )

    col.animation_data_clear()
    key_all(col, range(740, 753), foot, ["location"])
    col["glow"] = 0.25
    col["wet"] = 0.8
    _ = water_fx.lip(
        name="foot_sheet",
        f0=744,
        loc=(x0, y0, 0),
        r0=2.42,
        up=(1.2, 8.5),
        ou=(3.0, 8.5),
        tau=0.30,
        seed=4,
        life=0.7,
        lead=1.1,
        scale=1.1,
    )
    _ = water_fx.burst(
        name="foot_drops",
        f0=744,
        loc=(x0, y0, 0),
        r0=2.42,
        up=(1.5, 12.0),
        ou=(2.5, 11.0),
        tau=(0.12, 0.42),
        n=30000,
        rad=(0.0042, 0.022),
        life=(0.35, 1.0),
        square=1.0,
        seed=3,
        lead=1.1,
    )
    sq_ = spot((x0 - 7.5, y0 - 6.5, 3.4), (x0 - 1.2, y0 - 2.2, 0.5), 3600, 0.5, 0.7, "#FFE6C4", 0.4)
    sq_.visible_volume_scatter = False
    sq_.visible_glossy = False
    only([sq_], 740, 752)
    for f in fr(744, 752):
        u = (f - 744) / 8
        cam.at(
            f=f,
            loc=(x0 - 4.05 + 0.10 * u, y0 - 4.55 + 0.22 * u, 0.34 + 0.05 * u),
            look=(x0 - 1.25, y0 - 1.9, 0.86),
            lens=27,
            fstop=4.0,
            focus=(x0 - 2.0, y0 - 2.36, 0.6),
            roll=-1.5,
        )
    # ---- 2  752 the banner
    b0 = Vector((0, 120, 34))
    b = cathedral.thrown_banner("SNAP", m_.ban_black, b0, 752.8)
    only([b], 748, 761)
    fx_ = water_fx.shed(
        name="snap_drops",
        f0=752,
        loc=b0 + Vector((0, -0.25, -3.0)),
        size=(4.4, 3.4),
        speed=(2.0, 13.0),
        tau=(0.12, 0.35),
        n=1500,
        rad=(0.0022, 0.009),
        life=(0.25, 0.7),
        seed=8,
        lead=0.9,
    )
    only([fx_], 748, 761)
    sp = spot(b0 + Vector((-4.5, -7.5, 3.2)), b0 + Vector((0.3, 0, -3.1)), 5200, 0.55, 0.6, "#FFE2B8", 0.5)
    sp.visible_volume_scatter = False
    only([sp], 748, 761)
    for f in fr(752, 761):
        u = (f - 752) / 9
        e = 1 - (1 - u) ** 2
        cam.at(
            f=f,
            loc=b0 + Vector((-0.62 + 0.10 * e, -6.1 - 0.35 * e, -4.55 + 0.10 * e)),
            look=b0 + Vector((0.10, 0, -3.02)),
            lens=46 + 1.5 * e,
            fstop=2.4,
            focus=b0 + Vector((0, -0.1, -3.0)),
            roll=2.0,
        )
    # ---- 3  761 the keystone
    k0 = Vector((W / 2, row(8) + BAY / 2, SPR + ARISE + cathedral.Z0_))
    _ = water_fx.lock_spark(761.6, k0 + Vector((-0.70, 0, -0.25)), 1, 0.42)
    _ = water_fx.lock_spark(761.6, k0 + Vector((-0.70, 0, 1.35)), 2, 0.36)
    _ = water_fx.arc_spray(761.5, (W / 2, k0.y, SPR + cathedral.Z0_), math.pi / 2, cathedral.ASPAN, ARISE, 1)
    _ = opus_lib.empty("fl")
    lt = bl.exact(bpy.data.lights.new("LOCK", "POINT"), bpy.types.PointLight)
    lt.color = lin("#FFC47A")[:3]
    lt.shadow_soft_size = 0.3
    lo = bpy.data.objects.new("LOCK", lt)
    sc.collection.objects.link(lo)
    lo.location = k0 + Vector((-2.0, 0, -0.9))
    lo.visible_volume_scatter = False
    lo.visible_glossy = False
    for f, e in (
        (759, 0.0),
        (760, 0.0),
        (761, 0.0),
        (761.4, 620.0),
        (762, 520.0),
        (764, 150.0),
        (767, 20.0),
        (770, 0.0),
    ):
        lt.energy = e
        _ = lt.keyframe_insert("energy", frame=f)
    key_ = c.key[(1, 8)]
    key_.animation_data_clear()

    def kfn(o: bpy.types.Object, f: float) -> None:
        t = f - 761.45
        z = 1.7 * max(0.0, -t) if t < 0 else -0.05 * math.exp(-t / 1.5) * math.cos(t * 2.0)
        o.location = (k0.x, k0.y, k0.z + z)
        o["glow"] = float(0.0 if t < 0 else 1.1 * math.exp(-t / 3.0) + 0.15)

    key_all(key_, [755, 758, 760, 761, 761.45, 762, 763, 764, 765, 766, 768, 770], kfn, ["location", '["glow"]'])
    for f in fr(761, 766):
        u = (f - 761) / 5
        j = 0.03 * math.exp(-(f - 761) / 1.4) * math.cos(math.pi * f)
        cam.at(
            f=f,
            loc=k0 + Vector((-6.1 + 0.40 * u, -2.2 + 0.15 * u, -2.75 + j)),
            look=k0 + Vector((-0.45, 0.05, 0.52 + j * 0.6)),
            lens=42,
            fstop=2.4,
            focus=k0 + Vector((-0.85, 0, 0.75)),
            roll=-2.5 + j * 30,
        )
    # ---- 4  766 the boot
    # one step on every beat, counted from S07: her left foot lands on f766.5, on the side of the lens; the right one
    # swings past behind it
    foot_p = max(("sk_soleL", "sk_soleR"), key=lambda n: point_of(n, 767).y)
    f0 = point_of(foot_p, 770)
    f0 = Vector((f0.x, f0.y, 0))
    say("BOOT", foot_p, f0)  # where the sole lies flat
    # the water answers: a small crown round the heel on the beat, a wide one when the ball of the foot comes down,
    # beads, and rings on the mirror (water_fx.py)
    fore, heel = sole_hits(foot_p, f0)
    _ = water_fx.boot_splash(
        name="step",
        f0=f0,
        hits=[
            (fore.t, water_fx.Crown(fore.middle, fore.half)),
            (heel.t, water_fx.Crown(heel.middle, heel.half, push=0.74, n=11, seed=5, ahead=-0.15)),
        ],
        f1=777,
    )
    _ = water_fx.ripples(
        name="step_rings",
        steps=[
            Footfall(fore.t, f0.x + fore.middle[0], f0.y + fore.middle[1]),
            Footfall(heel.t, f0.x + heel.middle[0], f0.y + heel.middle[1], 0.8),
        ],
        lamps=[
            ((0.35, 0.9, 0.16), 60, 9.0, (1.0, 0.72, 0.36)),
            ((0.9, -0.3, 0.16), 60, 9.0, (1.0, 0.72, 0.36)),
            ((-0.2, 0.3, 0.9), 10, 0.8, (1.0, 0.9, 0.8)),
        ],
    )
    for f in fr(766, 778):
        u = (f - 766) / 12
        e = u * u * (3 - 2 * u)
        cam.at(
            f=f,
            loc=f0 + Vector((-1.02 + 0.05 * e, 0.52 - 0.20 * e, 0.082 + 0.015 * e)),
            look=f0 + Vector((0.02, -0.03 + 0.02 * e, 0.118)),
            lens=50,
            fstop=2.0,
            focus=f0 + Vector((-0.03, 0.02, 0.09)),
        )
    # ---- 5  778 flower, bow, tassel
    pts = {f: (point_of("orn_flower_dome", f), point_of("orn_threads", f)) for f in [777, *fr(778, 783), 783]}
    say("TASSEL", [(f, [round(q, 3) for q in p[1] - p[0]]) for f, p in pts.items()])
    for f in fr(778, 783):
        u = (f - 778) / 5
        p = pts[f][0]
        cam.at(
            f=f,
            loc=p + Vector((-0.84 + 0.05 * u, 0.20 + 0.03 * u, -0.150)),
            look=p + Vector((0.0, -0.082, -0.066)),
            lens=78,
            fstop=2.6,
            focus=p + Vector((-0.012, -0.02, -0.02)),
            roll=3 - 2 * u,
        )
    # ---- 6  783 the stroke becomes the baton

    stick, grip = stroke(rig)
    only(stick, 783, 790)
    pal = {f: a.point(f, "hand.R", grip) for f in [*range(781, 783), *fr(783, 789), 789, 790]}
    for f in fr(783, 789):
        u = (f - 783) / 6
        p = pal[f]
        cam.at(
            f=f,
            loc=p + Vector((-0.47 + 0.03 * u, 0.30 - 0.02 * u, 0.13)),
            look=p + Vector((0.0, -0.010, -0.022)),
            lens=62,
            fstop=3.2,
            focus=p + Vector((-0.034, 0.022, 0.006)),
            roll=-3,
        )
    for o in c.lance.values():
        for f, v_ in ((0, False), (783, True), (790, False)):
            o.hide_render = v_
            _ = o.keyframe_insert("hide_render", frame=f)
    cam.done()
    for f, d, key, shade, level, rim, line in (
        (744, (0, -0.95, -0.30), "#FFF1E2", "#A59DB4", 1.0, 1.0, 0.5),
        (765, (0, -0.95, -0.30), "#FFF1E2", "#A59DB4", 1.0, 1.0, 0.5),
        (766, (0.55, -0.70, -0.45), "#FFF4E6", "#9C96B0", 1.0, 1.0, 0.34),
        (777, (0.55, -0.70, -0.45), "#FFF4E6", "#9C96B0", 1.0, 1.0, 0.34),
        (778, (0.30, -0.80, -0.50), "#FFF6EA", "#A79DB2", 1.03, 0.45, 0.42),
        (782, (0.30, -0.80, -0.50), "#FFF6EA", "#A79DB2", 1.03, 0.45, 0.42),
        (783, (0.88, 0.10, -0.42), "#FFE8CC", "#B37A6C", 0.94, 0.35, 0.40),
        (788, (0.88, 0.10, -0.42), "#FFEFD8", "#C48F80", 1.0, 0.35, 0.40),
    ):
        soft = f < 783  # the daylight of the hall, until the last cut
        _ = toon.set_key(
            direction=d,
            key=key,
            shade=shade,
            level=level,
            rim=rim,
            rim_col="#FFC586",
            line=line,
            sky="#A6B2D4" if soft else None,
            ground="#D2A478" if soft else None,
            amb=1.45 if soft else None,
            kick=0.25 if soft else None,
            frame=f if f + 1 not in CUT else f + 0.92,
        )
    cut_keys(bpy.data.objects["TOON_KEY"], CUT)

def stroke(rig: bpy.types.Object) -> tuple[list[bpy.types.Object], Vector]:
    """the cursor as an endless upright line; from 784 on both ends run into her fist and leave a baton of 44 cm. -> its
    two halves, where she holds it (a point that the hand carries)"""
    m, nt, o = new_mat("STROKE")
    e = add_node(nt, "ShaderNodeEmission")
    put(e.inputs[0], lin("#FFEBCB"))
    put(e.inputs[1], 9)
    connect(nt, e.outputs[0], o.inputs["Surface"])
    material_cycles(m).emission_sampling = "NONE"
    ax = opus_lib.empty("STROKE_AX")
    g = anim.hold_prop(rig, ax, "hand.R", "stroke")
    out: list[bpy.types.Object] = []
    for nm, sg in (("up", 1), ("lo", -1)):
        bm = bmesh.new()
        _ = bmesh.ops.create_cone(bm, segments=20, radius1=1, radius2=1, depth=1)
        bmesh.ops.translate(bm, vec=(0, 0, 0.5 * sg), verts=list(bm.verts))
        me = bpy.data.meshes.new("stroke_" + nm)
        bm.to_mesh(me)
        bm.free()
        q = obj("stroke_" + nm, me, m)
        q.parent = ax
        out.append(q)
        for f in range(776, 792):
            t = f - 783.6
            u = max(0.0, min(1.0, t / 3.4))
            u = 1 - (1 - u) ** 3
            full = 0.365 if sg > 0 else 0.075
            r_ = 0.0030 + 0.0014 * math.exp(-abs(f - 783.6) / 1.0)
            q.scale = (r_, r_, (3.2 + (full - 3.2) * u))
            _ = q.keyframe_insert("scale", frame=f)
    return out, skeleton(rig).bones["hand.R"].head_local + g(0.0)

if __name__ == "__main__":
    S.run(build)
