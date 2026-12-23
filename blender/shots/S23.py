from __future__ import annotations

import math
import os
from typing import Final

from blender.lib.opus_lib import camera
from blender.lib.shot import Shot, ease
from blender.shots import act_a as aa, window2d
from blender.shots.window import (
    HERO,
    WIN,
    Projector,
    cam_key,
    dust,
    face_once,
    hall,
    haze,
    light_her,
    linear,
    rose_window,
    sanctuary,
    shafts,
    sky,
    steps_ground,
    steps_height,
    sweep_her,
)
from char.lib import anim, dyn, face, toon
from char.lib.acting import FaceTrack, Sway
from char.lib.gain import Gain

from mathutils import Vector
import numpy as np

S: Final[Shot] = Shot("S23", 1959, 2003, spp=48, vol_bounces=0)
AT: Final[tuple[float, float]] = (0.0, 211.25)
HIT: Final[int] = 1961  # the front of light meets her

def u_(a: float, b: float, f: float) -> float:
    return ease((f - a) / (b - a))

def build(shot: Shot) -> None:
    rig = shot.cast()
    g0 = steps_ground(*AT)
    head = Vector((AT[0], AT[1], g0 + 1.56))
    _ = sky("#0C0806", "#5A3A1C", 0.45, 2.0)
    _ = hall(lances=False, banners=False)
    w = rose_window("lit", gain=1.5)
    _ = sanctuary()
    c0 = Vector(WIN)
    src = c0 + Vector((0, 78, 13))
    full = window2d.slide(np.array([(1, 0, 1.0)] * 128), "fullc", sat=1.05, caustic=0.6)

    def gain(f: int) -> float:
        return u_(1959, 1968, f) * (1 + 0.8 * math.exp(-max(0, f - 1964) / 6))

    fall = (Vector((0, AT[1] + 0.15, g0)) - w.at(HERO)).normalized()
    p = Projector(w, src, full, power=9.0, gain=gain, f0=1958, f1=2004, radius=0.35, on="things")
    _ = Projector(w, w.loc - fall * 400, full, power=9.9, gain=gain, f0=1958, f1=2004, on="things", name="FLOORLIGHT")
    qs = shafts(w, fall, (-1.0, 213.1, g0 + 1.46), seed=11, level=1.5, hero=0.0, rim=(0.0, 0.10, 0.0))
    for f in range(1958, 2005, 2):
        qs["g"] = float(gain(f))
        _ = qs.keyframe_insert('["g"]', frame=f)
    _ = haze(
        size=(900, WIN[1] - 0.6, 116),
        loc=(0, (WIN[1] - 0.6) / 2, 57),
        far=300,
        level=0.055,
        color="#B8753C",
        scatter=0.0030,
        aniso=0.30,
        tint="#FFE6C2",
        fill=2.2,
    )
    # ---- body
    # She waits in the dark with her head down. The light is there first; the lids press together when it touches
    # them, the chin draws in; then, half a beat later than the light, the face comes up into it, the eyes open last
    # and stay. After that only hair and cloth move, and one long breath
    a_all = anim.Actor(rig, ground=steps_ground)
    a_all.place(AT, yaw=180)
    _ = a_all.idle(1900, 2100)
    a_all.breath = (1.5, 64.0)
    eyeto = w.at(HERO) - Vector((0, 0, 9))
    _ = a_all.look(lambda t: eyeto, 1966, 1980, w=0.78)
    _ = a_all.pose(1900, 1901, torso=(5, 0, 1), face=(15, 3, 2))
    _ = a_all.pose(HIT + 1, HIT + 6, torso=(3, 0, -1), face=(18.5, 4, -3), e="sine")
    _ = a_all.pose(HIT + 5, 1983, torso=(-5.5, 0, 2), face=(-7, -3.5, 0), e="sine")
    _ = a_all.pose(1980, 1990, torso=(-8.0, -1.2, -3), face=(-9, -5.0, -3), fwd=0.012, up=0.006, e="sine")
    _ = a_all.pose(1989, 2003, torso=(-4.0, -1.0, -5), face=(-5, -3.0, -5), fwd=0.022, e="sine")
    _ = a_all.arm("LR", a_all.hang(swing=2, out=3, bend=18, twist=2), 1900, 1901)
    _ = a_all.arm("LR", a_all.hang(swing=-12, out=12, bend=14, twist=-8), HIT, 1975, "sine")
    _ = a_all.hand("LR", "elegant", 1900, 1901)
    _ = a_all.sway(
        [
            Sway(f=1958),
            Sway(f=1967, go=HIT, up=-0.006, fwd=-0.012),
            Sway(f=1983, go=1970, up=0.004, fwd=0.004, side=0.008),
            Sway(f=1996, go=1984, side=-0.014, fwd=0.012, up=0.004, hips=(0, 1.5, -3)),
        ]
    )
    # Both arms hang open in the wind that the light brings; the chest takes it in and lets it go. (A hand that comes
    # up here to catch the light reads as a wave beside her face)
    _ = aa.arm(
        actor=a_all,
        sd="L",
        keys=[
            aa.Reach(f=1976, at=(0.30, -0.14, -0.90), el=(0.52, -0.74, -0.42), roll=18, flex=4, hand="elegant"),
            aa.Reach(f=1990, at=(0.34, -0.04, -0.88), roll=30, flex=-10),
            aa.Reach(f=2004, at=(0.38, 0.02, -0.86), roll=22, flex=-16),
        ],
        soft=1.6,
        start=1976,
        end=1986,
        lead=2.0,
    )
    _ = a_all.bake(shot.f0 - 2, shot.f1 + 1)
    # one long push, not gusts: the hair streams away from her as one river with a slow wave in it, never higher than
    # her face
    push = dyn.storm((-0.35, -1, 0.05), base=11.0, gust=3.5, gust_t=1.6, wave=5.0, wave_len=2.2, turb=0.6, lift=0.9)
    flow = dyn.strong_side(
        dir=(-0.35, -1, 0.06), base=9.5, gust=2.5, gust_t=2.2, wave=4.0, wave_len=2.2, turb=0.4, lift=0.9
    )
    blow = dyn.mix((HIT - 4, dyn.calm((0, -1, 0))), (HIT + 2, push), (1981, flow))
    stay = {"hair_f": Gain(wind=0.35, stiff=1.7)}
    _ = dyn.bake(rig, shot.f0, shot.f1, wind=blow, preroll=50, floor=steps_height, gain=stay)
    # ---- light on her: the front comes from the window, panes glide over face and dress
    key_ = (Vector((-0.30, -1, -0.38))).normalized()
    _ = toon.set_key(key_, key="#FFF3DC", shade="#8C7480", rim=0.0, rim_col="#FFE0A6", level=1.0, line=0.32)
    for f, sh, rm, mi in (
        (1959, "#70605E", 0.0, 0),
        (1964, "#8E6C5C", 0.35, 0),
        (1968, "#B98A70", 0.39, 0),
        (1974, "#DBA57E", 0.42, 0.42),
    ):
        # the half tone comes with the light
        _ = toon.set_key(
            direction=key_,
            key="#FFF6E6",
            shade=sh,
            rim=rm,
            rim_col="#FFB65E",
            level=1.0,
            line=0.32,
            mid=mi,
            frame=f,
        )

    # Upright edges only: the light goes over the face from the side, the shadow of one window bar follows it, from
    # brow to chin, and comes to rest on the hair beside the ear; the next one lies on the far shoulder. No line ever
    # lies across the nose
    # metres of that bar beside the middle of the face
    def bar(f: int) -> float:
        return (
            0.15 + 0.071 * (1966 - f)
            if f < 1966
            else 0.15 - 0.32 * (1 - (1 - min(1.0, (f - 1966) / 9.0)) ** 2) - 0.001 * max(0, f - 1975)
        )

    h_ = Projector(
        window=w,
        src=w.loc + Vector((-90, 300, 75)),
        picture=window2d.pane(),
        on="her",
        zoom=7.0,
        ref=head,
        slide=lambda f: (0.0, 0.0),
        gain=1.24,
        f0=1958,
        f1=2004,
        name="ONHER",
    )
    for f, a, k in ((1959, 0.34, 0.0), (1962, 0.42, 0.66), (1970, 0.47, 0.74), (1984, 0.49, 0.72)):
        light_her(h_, amb=a, key=k, frame=f, tint=(1.20, 0.84, 0.58))
    sweep_her(
        origin=head + Vector((0.13, 0.06, 0)),
        direction=(-1, -0.28, 0),
        keys=[(1959, -0.12), (HIT, -0.02), (1967, 0.20), (1973, 0.72), (1977, 1.9)],
        soft=0.012,
        bars=[([(f, 0.141 - 0.963 * (bar(f) + q)) for f in range(1959, 2005)], 0.021) for q in (0.0, 0.385)],
    )
    linear(toon.key_light())
    # ---- face
    # the eyes stay with the window
    gx: list[tuple[float, float]] = []
    gy: list[tuple[float, float]] = []
    down = head + Vector((0, 0.9, -0.75))
    for f in range(shot.f0, shot.f1 + 1):
        shot.scene.frame_set(f)
        x, y = face.gaze_to(rig, down.lerp(eyeto, u_(1967, 1974, f)), f)
        gx.append((f, x))
        gy.append((f, y))
    trk: FaceTrack = {
        "blink": [
            (1959, 0.72),
            (1962, 0.76),
            (1964.5, 1.0),
            (1967.5, 1.0),
            (1971, 0.62),
            (1974, 0.10),
            (1976, 0.0),
            (1981.5, 0.0),
            (1984.6, 0.94),
            (1986.2, 0.96),
            (1990.5, 0.04),
            (1997, 0.0),
        ],
        "squint": [(1962, 0.0), (1965, 0.35), (1970, 0.20), (1975, 0.0)],
        "wide": [(1959, 0), (1970, 0), (1977, 0.42), (1992, 0.32)],
        "brow_angle": [(1959, 0.0), (1965, -0.25), (1973, 0.10), (1984, 0.06)],
        "brow_raise": [(1959, 0), (1969, 0), (1977, 0.35)],
        "eye_glow": [(1959, 0), (1968, 0), (1977, 0.22), (2003, 0.30)],
        "open": [(1968, 0), (1978, 0.12), (1994, 0.05)],
        "blush": [(1959, 0.3), (1980, 0.55)],
        "iris_reflection": [(1959, None), (1966, iris_window())],
        "reflection": [(1959, 0), (1966, 0), (1974, 0.78)],
        "reflection_size": [(0, 1.0)],
        "reflection_y": [(0, 0.06)],
        "highlight": [(1959, 0.35), (1968, 1.0)],
        "gaze_x": gx,
        "gaze_y": gy,
    }
    out = face_once(trk, shot.f0, shot.f1, 3072, (None, "eyes"), "face_s23")
    _ = face.apply_face(None, out, shot.f0, shot.f1)
    # ---- camera: on the window side, a little to her left, slightly below her eyes
    cam = camera((0, 0, 0), lens=62, fstop=2.4, focus=2)
    for f in range(shot.f0 - 1, shot.f1 + 2):
        u = (f - shot.f0) / (shot.f1 - shot.f0)
        az = math.radians(33 - 5 * u)
        r_ = 2.02 - 0.24 * ease(u)
        q = head + Vector((-math.sin(az) * r_, math.cos(az) * r_, -0.10))
        ai = head + Vector((-0.055, -0.03, -0.055))
        cam_key(cam, f, q, ai, focus=(q - head).length - 0.05)
    # ---- air
    _ = dust(
        beam=p,
        box0=(-9, 150, 0.2),
        box1=(9, 212, 14),
        n=2600,
        size=(0.004, 0.014),
        gain=2.1,
        drift=(-0.6, -5.0, 0.5),
        swirl=0.4,
        px=0.00030,
    )
    _ = dust(
        beam=p,
        box0=(-2.2, AT[1] - 2.5, g0 + 0.3),
        box1=(2.2, AT[1] + 0.6, g0 + 3.0),
        n=150,
        size=(0.0010, 0.0034),
        gain=3.6,
        drift=(-0.8, -4.5, 0.6),
        swirl=0.12,
        seed=5,
        name="NEAR",
    )

def iris_window() -> str:
    """the burning window as it stands in her iris: twenty-four pointed petals, long and short, and in the white heart
    the upright stroke"""
    from PIL import Image, ImageFilter

    p = f"{window2d.CACHE}/iris_window_{window2d.drawing_mark()}.png"
    if not os.path.exists(p):
        n = 1024
        e = 1.12
        x_, y_ = np.meshgrid(np.linspace(-e, e, n), np.linspace(e, -e, n))
        r = np.hypot(x_, y_)
        m = window2d.pane_map(n, e, lead=0.006)
        t = window2d.tints(56, 0.8)
        c = np.zeros((n, n, 4))
        pet = (m >= 0) & (m < window2d.PETALS)
        col = 0.40 * t[np.clip(m, 0, 127)] + 0.60 * np.array([1.0, 0.86, 0.55])
        c[pet, :3] = col[pet]
        c[pet, 3] = 1
        h = np.clip((window2d.RH - r) / 0.02, 0, 1)[..., None]
        ring = np.array([1.0, 0.90, 0.66])
        c[..., :3] = c[..., :3] * (1 - h) + ring * h
        c[..., 3] = np.maximum(c[..., 3], h[..., 0] * 0.80)
        k = (m == HERO) | ((np.abs(x_) < window2d.HA * 1.25) & (np.abs(y_) < 0.155))
        c[k] = (1, 1, 1, 1)
        c[..., :3] = np.clip(c[..., :3], 0, 1) ** (1 / 2.2)
        Image.fromarray((c * 255).astype("u1"), "RGBA").filter(ImageFilter.GaussianBlur(2)).save(p)
    return p

if __name__ == "__main__":
    S.run(build)
