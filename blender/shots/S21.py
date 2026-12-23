from __future__ import annotations

import math
from typing import Final

from blender.lib.opus_lib import camera
from blender.lib.shot import Shot, ease
from blender.shots import act_a as aa, quill, window2d
from blender.shots.window import (
    GLYPH,
    HERO,
    NIGHT,
    WIN,
    Projector,
    cam_key,
    cameras,
    dust,
    face_once,
    hall,
    haze,
    light_her,
    light_ink,
    linear,
    moonlight,
    puffs,
    rose_window,
    sanctuary,
    screen,
    show,
    sky,
    steps_ground,
    steps_height,
    stroke,
    write_light,
)
from char.lib import anim, dyn, face, toon
from char.lib.acting import Sway
from char.lib.face import Track as FaceTrack
from common.bl import curve, lamp, mesh, number, put, scene_cycles, tree, world
from common.kinds import xyz

import bpy
from mathutils import Matrix, Vector
import numpy as np

S: Final[Shot] = Shot("S21", 1824, 1913, spp=72, vol_bounces=0, mblur=True, shutter=0.4)
# her hair is lit from the side or from behind: every thread catches the light by itself (hairlook.py)
toon.AIR.silk = 0.6
# two quiet steps back
FROM: Final[tuple[float, float]] = (0.0, 212.15)
AT: Final[tuple[float, float]] = (0.0, 211.25)
CROSS: Final[int] = 1899
CUT: Final[tuple[int, int, int]] = (1824, 1841, 1863)

def out_(f: int) -> float:
    return 1 - ease((f - 1900) / 6)  # the hall holds its breath: all light leaves it

def build(shot: Shot) -> None:
    scene_cycles(shot.scene).adaptive_threshold = 0.04  # soft dark backgrounds: the grain of the finish hides the rest
    rig = shot.cast()
    g0s = steps_ground(*AT)
    head = Vector((AT[0], AT[1], g0s + 1.565))
    _ = sky("#060507", "#24180F", 0.5, 2.2)
    sw = next(n for n in tree(world()).nodes if n.type == "BACKGROUND")
    for f in (1899, 1903, 1907):
        put(sw.inputs[1], 0.5 * out_(f))
        _ = sw.inputs[1].keyframe_insert("default_value", frame=f)
    _ = hall(lances=False, banners=False)
    w = rose_window("one_dark", gain=0.98)
    _ = sanctuary()
    _ = screen()
    st = np.array([(1, 0, 1.0)] * 128)
    st[HERO] = (0, 0, 0)
    pic = window2d.slide(st, "one_dark")
    picc = window2d.slide(st, "one_darkc", caustic=0.55)
    d = Vector((0, -math.cos(math.radians(36)), -math.sin(math.radians(36))))

    def gn_(f: int) -> float:
        return out_(f) * (1.0 if f < CUT[2] else 0.34)

    ps = Projector(w, w.loc - d * 400, pic, power=5.0, gain=gn_, f0=1824, f1=1913, on="her")
    _ = Projector(w, w.loc - d * 400, picc, power=8.5, gain=gn_, f0=1824, f1=1913, name="HALLLIGHT")
    for i in range(128):
        if i != HERO:
            for f in (1899, 1901, 1903, 1905, 1907):
                w.key(i, f, gain=0.98 * out_(f))
    for f, v in ((1845, 0), (1847, 0.55), (1850, 0.12), (1853, 0), (1857, 0), (1859, 0.75), (1862, 0.10), (1866, 0)):
        w.key(HERO, f, flash=v * 0.30, gain=0.0)  # twice the letters try to light up, on the riff, and fail
    hz = haze(
        size=(900, 900, 116),
        loc=(0, 440, 57),
        far=420,
        level=0.050,
        color="#A8683A",
        scatter=0.0009,
        aniso=0.35,
        tint="#FFE2B8",
        fill=3.2,
    )
    em = next(n for m in mesh(hz).materials if m for n in tree(m).nodes if n.type == "EMISSION")
    lv = number(em.inputs[1])
    for f in (1899, 1903, 1907):
        put(em.inputs[1], lv * out_(f))
        _ = em.inputs[1].keyframe_insert("default_value", frame=f)
    mo = moonlight(NIGHT.d, key=3.0, air=115.0, leak=0.02, shafts=NIGHT.shafts, color="#C9D4E4")
    for o in mo[:2]:
        e_ = lamp(o).energy
        for f in (1862, 1863, 1899, 1903, 1907):
            lamp(o).energy = e_ * out_(f) * (1.0 if f < CUT[2] else 0.55)
            _ = lamp(o).keyframe_insert("energy", frame=f)
    # ---- the line
    az = math.radians(56)
    view_ = Vector((math.sin(az), -math.cos(az), 0))
    right = Vector((view_.y, -view_.x, 0))
    tilt = (Matrix.Rotation(math.radians(9), 3, "Z") @ right).normalized()
    ems = 0.165
    digit = head + Vector((-0.045, 0.528, -0.155))
    probe = write_light("light = 0", (0, 0, 0), tilt, em=ems, mat=light_ink(hot=3.6))
    for letter in probe.strokes:
        for o in letter:
            bpy.data.objects.remove(o)
    org = digit - tilt * (probe.at(8, (0.25, 0)).dot(tilt)) - Vector((0, 0, 0.32 * ems))
    ink = write_light("light = 0", org, tilt, em=ems, r=0.0050, mat=probe.mat)
    line = [o for letter in ink.strokes for o in letter]
    zero = ink.strokes[8][0]
    rest = [o for o in line if o is not zero]

    def glow(f: float) -> float:
        return (0.62 + 0.08 * math.sin(f * 0.9) * math.sin(f * 0.37)) * (
            1 if f < CROSS else 1.15 + 1.5 * math.exp(-(f - CROSS) / 2.2)
        )

    for f in range(1862, 1914):
        for k, o in enumerate(rest):
            o.color = (glow(f - k * 0.35 if f > CROSS else f + k * 0.7), 0, 0, 1)
            _ = o.keyframe_insert("color", index=0, frame=f)
    show(line, (1863, 1913))
    zero.hide_render = False
    zero.animation_data_clear()
    show([zero], (1863, CROSS - 1))
    for f in range(1862, CROSS + 1):
        zero.color = (glow(f) * 0.95, 0, 0, 1)
        _ = zero.keyframe_insert("color", index=0, frame=f)
    # the new digit: a short flag, then one upright stroke
    a = ink.at
    p0, p1, p2 = a(8, (0.10, 0.53)), a(8, (0.25, 0.70)), a(8, (0.25, -0.03))
    one = [
        stroke("ONE0", [p0, p1], 0.0056, ink.mat, smooth=False, taper=0.4),
        stroke("ONE1", [p1, p2], 0.0062, ink.mat, smooth=False, taper=0.15),
    ]
    show(one, (1893, 1913))
    w0, w1, w2_ = 1894, 1897, 1901
    for o, b, c in ((one[0], w0, w1), (one[1], w1, w2_)):
        for f, v in ((b, 0.0), (c, 1.0)):
            curve(o).bevel_factor_end = v
            _ = curve(o).keyframe_insert("bevel_factor_end", frame=f)
        linear(curve(o))
        for f in range(1893, 1914):
            o.color = (
                (1.35 + 1.3 * math.exp(-abs(f - CROSS) / 2.5))
                * (1 if f < 1903 else 0.55 + 0.45 * math.exp(-(f - 1903) / 3)),
                0,
                0,
                1,
            )
            _ = o.keyframe_insert("color", index=0, frame=f)
    # the zero springs open where the pen crosses it and falls away as sparks
    rng = np.random.default_rng(4)
    g0 = GLYPH["0"].strokes[0]
    for k in range(9):
        q = g0[k * 3 : k * 3 + 5]
        q = q if len(q) > 1 else g0[-3:]
        c = a(8, (float(np.mean([x for x, _ in q])), float(np.mean([y for _, y in q]))))
        o = stroke(f"BIT{k}", [a(8, x) - c for x in q], 0.0046, ink.mat, taper=0.5)
        v = (c - a(8, (0.25, 0.32))) * float(rng.uniform(0.9, 1.7)) + ink.right * float(rng.uniform(-0.02, 0.05))
        ax = Vector(rng.normal(size=3).tolist()).normalized()
        o.rotation_mode = "AXIS_ANGLE"
        for f in range(CROSS, CROSS + 10):
            t = f - CROSS
            o.location = c + v * (1 - math.exp(-t / 3.5)) * 1.5 + Vector((0, 0, -0.0011 * t * t))
            o.rotation_axis_angle = (0.20 * t * float(rng.uniform(0.6, 1.4)) ** 0, *ax)
            o.scale = (max(0.01, 1 - t / 9.5),) * 3
            o.color = (1.5 * math.exp(-t / 4), 0, 0, 1)
            for p in ("location", "rotation_axis_angle", "scale"):
                _ = o.keyframe_insert(p, frame=f)
            _ = o.keyframe_insert("color", index=0, frame=f)
        linear(o)
        show([o], (CROSS, CROSS + 9))
    # ---- her
    pen = stroke(
        name="PEN",
        ps=[(0, 0, -0.048), (0, 0, 0.0), (0, 0, 0.12)],
        r=0.0034,
        mat=light_ink("W_PEN", level=1.0, hot=2.4),
        taper=0.9,
    )
    tipf = quill.hold(rig, pen)

    her = anim.Actor(rig, ground=steps_ground)
    her.place(FROM, yaw=180)
    _ = her.idle(1780, 1990)
    _ = her.step_back(AT, (1824, 1835, 1846, 1857), "R", lead=16, settle=5)
    # begun before the cut, over before the close shot; the hips sink a little into every step (without that they hop
    # 17 mm in one frame when the front foot comes off the floor)
    her.add("hips.up", lambda t: -0.0098 * (1 + math.cos(2 * math.pi * (t - 1825.6) / 11.25)), 1800, 1860, 8)
    eye = w.at(HERO)
    _ = her.look(eye, 1800, 1801, until=1850, out=8)
    _ = her.look(digit, 1852, 1860, w=0.72)
    _ = her.pose(1840, 1850, torso=(-1, 1, 0), face=(-2, 7, 0))
    _ = her.pose(1856, 1866, torso=(3, 1.2, 4.7), face=(1, 9.5, -2))
    _ = her.pose(1880, 1888, face=(0, 1.5, 0))
    _ = her.arm("L", her.wristed((0.80, 0.46, -0.18), (0.35, -0.35, -0.87), roll=-70, flex=-12))
    _ = her.arm("R", her.wristed((0.15, 0.24, 0.84), (0.55, -0.48, -0.68), roll=40, dev=-22))
    _ = her.arm("L", her.hang(swing=-5, out=2, bend=18, twist=4, wrist=6, drop=2), 1819, 1845, "sine")
    _ = her.arm("R", her.hang(swing=-2, out=3, bend=24, twist=4, wrist=4, drop=2), 1816, 1840, "sine")
    _ = her.hand("R", quill.HAND, 1700, 1701, free=0.0)
    _ = her.hand("L", "court", 1700, 1701)  # both arms still come down from the last picture of S20
    # she thinks like somebody who thinks: one hand carries the elbow of the other, the pen rests beside her chin
    # (THINK)
    # the pen stands up beside her cheek: she has stopped writing and looks. Forearm and wrist stay inside what an arm
    # can do (all turns were scanned: 72 degrees of pronation, 35 of extension)
    think = her.wristed(
        at=lambda t: (
            -0.045 + 0.008 * math.sin((t - 1862) / 6.5),
            0.56,
            -0.085 - 0.026 * ease((t - 1868) / 5) + 0.018 * ease((t - 1873) / 3.5),
        ),
        elbow=(0.10, 0.86, -0.50),
        roll=lambda t: -70 + 5 * ease((t - 1868) / 6),
        flex=lambda t: -32 - 5 * ease((t - 1868) / 5),
        dev=lambda t: 12 + 3 * math.sin((t - 1863) / 5.0),
        space="chest",
    )
    _ = her.arm("R", think, 1843, 1860, "sine")
    _ = her.hand(
        sd="L",
        name={
            "thumb": (0, 4, 4, 14),
            "index": (16, 22, 12, 4),
            "middle": (20, 24, 13, 0),
            "ring": (22, 25, 13, 2),
            "pinky": (20, 24, 12, 6),
        },
        start=1846,
        end=1860,
    )
    wr = anim.Wrist(roll=83, flex=14, dev=lambda t: -16 - 3 * ease((t - w1 + 1) / 6), elbow=(0.32, -0.30, -0.90))
    # out of the picture she turns a little towards the line: her right shoulder comes free
    _ = her.ly("root.yaw", lambda t: 180 + 14.6 * ease((t - 1846) / 14), 1845, 1846)
    follow = her.write_line(
        stroke=[p0, p1, p2],
        start=w0,
        end=w2_,
        sd="R",
        tip=tipf(-0.048),
        hand=quill.HAND,
        lead=21,
        until=1990,
        normal=(head - digit) * Vector((1, 1, 0)),
        wrist=wr,
    )
    # the pen comes up close before her, then goes out to the nought from the side, not through it, stops above its
    # left shoulder and sets the point down; the grip is turned so that the lens sees thumb and forefinger on the pen.
    # When the stroke stands the hand leaves it alone
    nn = ((head - digit) * Vector((1, 1, 0))).normalized()

    def gg(t: float) -> float:
        return 1 - 0.80 * ease((t - 1874.0) / 14.0) - 0.20 * ease((t - 1889.0) / 5.0)

    _ = her.arm(
        sd="R",
        fn=her.wristed(
            at=lambda t: (
                follow(t)
                + nn * (0.07 * gg(t) + 0.05 * ease((t - w2_) / 8))
                + right * (0.085 * gg(t) + 0.055 * ease((t - w2_ - 0.5) / 6))
                + Vector((0, 0, 0.030 * gg(t) + 0.012 * ease((t - w2_ - 0.5) / 6)))
            ),
            elbow=wr.elbow,
            roll=wr.roll,
            flex=wr.flex,
            dev=wr.dev,
            space="world",
            tip=tipf(-0.048),
        ),
        start=1874.5,
        end=1888.5,
        e="io",
        lock=True,
    )
    # she reads the line and stands still; lets the weight down before the hand sets off, breathes in while the pen
    # rises, waits above the nought, puts herself into the one stroke, and does not move until the light has gone
    _ = her.sway(
        [
            Sway(f=1862),
            Sway(f=1869.5, go=1864, up=0.004, side=0.010, torso=(-1.5, 1.0, 1.5), face=(3.0, 3.5, -3.0), late=-2),
            Sway(
                f=1875,
                go=1869.5,
                up=-0.012,
                side=0.014,
                hips=(0, -1, -2),
                torso=(3.0, 0.5, -0.5),
                face=(-4.5, -2.5, 2.5),
                late=1,
            ),
            Sway(
                f=1889,
                go=1875.5,
                up=0.004,
                side=-0.018,
                fwd=0.020,
                hips=(1, 1.5, 4),
                torso=(1.5, 1.0, 7.0),
                face=(3.0, 3.0, -3.5),
                late=2,
            ),
            Sway(f=1894, go=1890, up=0.010, side=-0.018, fwd=0.016, torso=(-2.5, 1.5, 6.0), face=(1.0, 3.0, -2.5)),
            Sway(
                f=1901,
                go=1895,
                up=-0.014,
                side=0.012,
                fwd=0.026,
                hips=(2, 0, -3),
                torso=(6.2, -1.0, -6.0),
                face=(2.0, -1.5, 3.0),
                late=1,
                over=0.10,
            ),
            Sway(
                f=1908,
                go=1902,
                up=0.0,
                side=0.010,
                fwd=0.004,
                hips=(0, 0, -2),
                torso=(-3.0, -0.5, -3.0),
                face=(-6.5, -1, 1.0),
                late=-2,
            ),
            Sway(f=1918, go=1909, torso=(-1.0, 0, -3.0), face=(-4.5, 0, 1.0)),
        ]
    )
    cup = aa.curve(
        keys=[(f, xyz(her.point(float(f), "forearm.R") + Vector((0, 0, -0.062)))) for f in range(1844, 1886, 2)],
        soft=1.2,
    )
    f_l, p_l = her.hand0["L"]  # the palm lies under the elbow, wherever it is, until the arm goes out to write
    _ = her.arm(
        sd="L",
        fn=her.wristed((0.46, 0.70, -0.34), (0.86, -0.10, -0.50), roll=-10, flex=0, dev=0, space="chest"),
        start=1840,
        end=1850,
        e="sine",
    )
    # out of the picture it goes round in front of the sash: straight up it would lift the sash onto the sleeve
    _ = her.arm(
        sd="L",
        fn=aa.tool(
            actor=her,
            at=lambda t: Vector(cup(min(t, 1880.0))),
            elbow=(0.92, 0.04, -0.38),
            roll=lambda t: -52.0,
            flex=lambda t: -10.0,
            dev=lambda t: 4.0,
            tip=f_l * 0.062 + p_l * 0.018,
        ),
        start=1849,
        end=1861,
        e="sine",
    )
    _ = her.arm(
        sd="L",
        fn=her.wristed(lambda t: (-0.20, 0.62, -0.56), (0.84, 0.0, -0.54), roll=30, flex=10, dev=4, space="chest"),
        start=1877,
        end=1891,
        e="sine",
    )
    _ = her.bake(shot.f0 - 2, shot.f1 + 1)
    # her locks must not hang over the writing arm
    _ = dyn.bake(
        rig=rig,
        f0=shot.f0,
        f1=shot.f1,
        wind=dyn.mix(
            (1800, dyn.sea_breeze((0.2, -1, 0.0), k=0.62)),
            (1846, dyn.sea_breeze((0.2, -1, 0.0), k=0.62)),
            (1858, dyn.calm((0.25, -1, 0.05), k=1.0)),
            (1866, dyn.sea_breeze((0.55, -1, 0.05), k=0.55)),
        ),
        preroll=60,
        floor=steps_height,
        colliders=[c for c in dyn.COLLIDERS if c[0] not in ("forearm.R", "hand.R")],
    )
    # her light: the window from the front in the wide, the line of light in the close shot
    tc = org + tilt * 0.42
    k2 = (head - tc).normalized() + Vector((0, 0, -0.36))
    _ = toon.set_key(d, key="#FFE9CC", shade="#B08A74", rim=1.0, rim_col="#FFD08A", level=0.95, line=0.6, frame=1824)
    _ = toon.set_key(d, key="#FFE9CC", shade="#B08A74", rim=1.0, rim_col="#FFD08A", level=0.95, line=0.6, frame=1862)
    for f in range(1863, 1914):
        e = glow(f)
        # her own hair and collar shade her, the writing hand does not: its shadow would run across her face
        _ = toon.set_key(
            direction=k2,
            key="#FFE4BE",
            shade="#625A70",
            rim=0.55 * out_(f),
            rim_col="#FFB765",
            level=0.16 + 0.98 * min(1.25, e / 0.62),
            line=0.36,
            frame=f,
            sky="#B6B4C8",
            ground="#D2A47C",
            soft=0.04,
            mid=0.60,
            deep=0.75,
            amb=1.4,
            pen=0.8,
            occ=1.2,
            kick=0.35 * out_(f),
            reach=0.16,
        )
    # the hand that writes is seen against its own light: the pen lights the fingers that hold it
    for mn in ("skin.hand", "nail"):
        for n in tree(bpy.data.materials[mn]).nodes if mn in bpy.data.materials else ():
            if n.type == "GROUP" and "Hug" in n.inputs:
                put(n.inputs["CastScale"], 0.45)
                h_ = n.inputs["Hug"]
                for f, v in ((1863, 0.32), (1902, 0.32), (1905.5, 0.43)):
                    put(h_, v)
                    # when she takes the hand back, a dimple at the root of the thumb would turn into the shade: a
                    # dark dot
                    _ = h_.keyframe_insert("default_value", frame=f)
    for o in bpy.data.objects:  # and its fingers are drawn: a firmer line than the rest of her has at this distance
        if o.name.startswith(("hand_R", "nails_R")) and "Outline" in o.modifiers and o.animation_data:
            for q_ in o.animation_data.drivers:
                if "Outline" in q_.data_path and "thickness" in q_.data_path:
                    if q_.driver:
                        q_.driver.expression = f"1.9*({q_.driver.expression})"
    tk = toon.key_light()
    linear(tk)
    light_her(ps, 0.62, 0.85, frame=1862, tint=(1.0, 0.88, 0.76))
    light_her(ps, 1.0, 0.0, frame=1863)
    # ---- face
    gx: list[tuple[float, float]] = []
    gy: list[tuple[float, float]] = []

    # her eyes run along the line to its last sign
    def read(f: int) -> Vector:
        return a(0, (0.2, 0.35)).lerp(digit, ease((f - 1864.5) / 7.5))

    for f in range(1863, 1914):
        t = read(f) if f < 1892 else follow(min(f, w2_))
        x, y = face.gaze_to(rig, t, f)
        gx.append((f, x))
        gy.append((f, y))
    trk: FaceTrack = {
        "blink": [
            (1863, 0.10),
            (1868, 0.05),
            (1871, 0.34),
            (1874, 0.30),
            (1875.5, 1.0),
            (1877, 1.0),
            (1881, 0.06),
            (1887, 0.04),
            (1894, 0.14),
            (1899, 0.0),
        ],
        "squint": [(1866, 0.0), (1871, 0.22), (1876, 0.05), (1887, 0.0), (1894, 0.14), (1899, 0.0)],
        "brow_angle": [(1863, 0.05), (1870, -0.06), (1882, 0.02), (1896, -0.20), (1904, -0.02)],
        "brow_raise": [(1863, 0.10), (1867, 0.20), (1871, 0.0), (1880, 0.06), (1896, -0.02), (1904, 0.14)],
        "eye_glow": [(1863, 0.08), (1896, 0.14), (1900, 0.45), (1908, 0.25)],
        "mouth": "neutral",
        "wide": [(1863, 0.16), (1887, 0.14), (1894, 0.08), (1900, 0.26)],
        "gaze_x": gx,
        "gaze_y": gy,
    }
    out = face_once(trk, 1863, 1913, 2560, (None,), "face_s21")
    _ = face.apply_face(None, out, 1863, 1913)
    _ = puffs(
        window=w,
        events=[(follow(f), f, 0.16 if f < CROSS - 1 else 0.45) for f in range(w0, w2_ + 1)]
        + [(a(8, (0.25, 0.32)), CROSS, 1.0)],
        n=90,
        size=(0.0007, 0.0032),
        speed=0.55,
        life=13,
        color="#FFD9A0",
        gain=5.0,
        g=0.9,
        shards=False,
    )
    # ---- cameras
    c1 = camera((0, 0, 0), lens=17)
    c2 = camera((0, 0, 0), lens=41, fstop=0.16, focus=5)
    c3 = camera((0, 0, 0), lens=50, fstop=1.0, focus=2.6)
    for f in range(1823, 1842):
        u = (f - 1824) / 17
        cam_key(c1, f, (-0.66 + 0.05 * u, 208.75 - 0.12 * u, g0s + 0.62), (0.62, WIN[1], 16.2 + 0.5 * ease(u)))
    for f in range(1840, 1864):
        u = (f - 1841) / 22
        ls, t, up_ = w.view(
            i=HERO, dist=10.2 - 1.0 * u, side=-1.5 + 0.6 * u, rise=-2.6 + 0.3 * u, look=(0.0, -0.69), roll=-3 + 2 * u
        )
        cam_key(c2, f, ls, t, up_, focus=10.2 - 1.0 * u)
    for f in range(1862, 1915):
        u = (f - 1863) / 50
        m = head + right * (-0.474 + 0.06 * ease(u)) + Vector((0, 0, -0.105))
        q = m - view_ * (2.80 - 0.41 * ease(u)) + Vector((0, 0, -0.03))
        cam_key(c3, f, q, m, focus=(q - head).length - 0.05)
    cameras((CUT[0], c1), (CUT[1], c2), (CUT[2], c3))
    _ = dust(ps, (-6, 196, 0.2), (6, 226, 12), n=700, size=(0.002, 0.007), gain=0.8, px=0.0003, pmax=0.0007)

if __name__ == "__main__":
    S.run(build)
