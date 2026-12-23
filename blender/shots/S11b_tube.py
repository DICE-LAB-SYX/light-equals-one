from __future__ import annotations

from types import ModuleType
from typing import TYPE_CHECKING, Final

from blender.lib.opus_lib import box, camera, emit, sun
from blender.lib.shot import R, Shot
from blender.lib.stream import Stream
from blender.shots import act_a as aa, seq
from blender.shots.bigsea import dawn, wave_mat
from char.lib.gain import Gain
from common.bl import lens, scene_cycles
from fx import plan11

from mathutils import Matrix, Quaternion

if TYPE_CHECKING:
    from char.lib.anim import Actor

KIT: Final[ModuleType] = aa
S: Final[Shot] = Shot("S11", 924, 1013, spp=40)
CUT: Final[tuple[int, int]] = plan11.CUTS["B"]
F0: Final[int] = CUT[0]
F1: Final[int] = CUT[1]
S.only = set(range(F0, F1 + 1))
C: Final[str] = R + "/cache/s11/B/"

def act(actor: Actor) -> None:
    """She walks through the nave of water and carries its crest on one open hand. It is heavy: at every foot fall the
    body gives first and the hand two or three frames after it, and it never quite comes back; the right shoulder goes
    down with it.
    On beat 5 the lip lands beside her (969) and so does her foot: the blow presses her together, a hand's breadth,
    the other arm opens for balance. Then she breathes in and pushes the whole sea up, higher than it was, and walks
    on. The head stays where a crown would sit."""

    def x(f: float) -> tuple[float, float]:
        return (float(plan11.her_b(f)[0]), 0.0)

    actor.place(x(946.5), -90)
    # a foot on every beat: 957.75, 969 (the lip), 980.25
    _ = actor.walk([x(946.5), x(991.5)], 946.5, 991.5, run_in=True, stop=False, first="L", arms=0.9)
    _ = aa.arm(
        actor=actor,
        sd="R",
        keys=[
            aa.Reach(f=900, at=(0.82, 0.24, 0.25), el=(0.26, -0.50, -0.84), roll=-72, flex=-20, dev=4, hand="open"),
            aa.Reach(f=958.2, at=(0.82, 0.24, 0.26)),
            aa.Reach(f=962, at=(0.845, 0.30, 0.05), flex=-32),
            aa.Reach(f=965.2, at=(0.83, 0.29, 0.11), flex=-22),
            aa.Reach(f=969.2, at=(0.79, 0.35, -0.03), el=(0.32, -0.58, -0.76), flex=-28, roll=-68),
            aa.Reach(f=972.9, at=(0.69, 0.43, -0.31), el=(0.50, -0.70, -0.50), flex=-42, roll=-62),
            aa.Reach(f=974, at=(0.70, 0.42, -0.26), flex=-40),
            aa.Reach(f=977, at=(0.79, 0.29, 0.22), el=(0.28, -0.52, -0.82), flex=-18, roll=-74),
            aa.Reach(f=980.6, at=(0.76, 0.18, 0.60), flex=-20, roll=-84),
            aa.Reach(f=988, at=(0.74, 0.14, 0.66), flex=-24),
        ],
        soft=0.95,
    )
    _ = aa.arm(
        actor=actor,
        sd="L",
        keys=[
            aa.Reach(f=946.5, at=(0.24, 0.28, -0.90), el=(0.55, -0.75, -0.30), roll=12, flex=6, dev=0, hand="elegant"),
            aa.Reach(f=958, at=(0.30, -0.16, -0.92)),
            aa.Reach(f=964, at=(0.33, 0.08, -0.92)),
            aa.Reach(f=969, at=(0.38, 0.26, -0.86), roll=22),
            aa.Reach(f=973.2, at=(0.78, 0.32, -0.48), el=(0.45, -0.70, -0.55), roll=52, flex=-18, hand="open"),
            aa.Reach(f=978, at=(0.66, 0.10, -0.68), roll=40, flex=0),
            aa.Reach(f=985, at=(0.44, -0.10, -0.86), roll=22, hand="elegant"),
        ],
        soft=1.15,
    )
    aa.flow(
        actor=actor,
        keys=[
            aa.Stance(f=900, side=0.0, up=0.0, torso=(-5, 4, 3), face=(1, -2, -3)),
            aa.Stance(f=957, side=0.0, up=0.0, torso=(-5, 4, 3), face=(1, -2, -3)),
            aa.Stance(f=960, up=-0.014, torso=(4, -1, 1), face=(-5, 1, -1)),
            aa.Stance(f=963.6, up=0.0, torso=(-5, 1, -1), face=(3, -1, 0)),
            aa.Stance(f=968, side=0.004, up=-0.005, torso=(-3, -3, -5), face=(2, 2, 3)),
            aa.Stance(f=971.2, side=-0.010, up=-0.044, hips=(4, 0, 0), torso=(12, -7, -8), face=(-9, 6, 7)),
            aa.Stance(f=972.4, side=-0.010, up=-0.040, torso=(11, -6.5, -8), face=(-9, 6, 7)),
            aa.Stance(f=976, up=-0.006, hips=(-1, 0, 0), torso=(-6, 1.5, 1), face=(3, -2, 1)),
            aa.Stance(f=980, side=-0.016, up=0.004, hips=(-2, 0, 0), torso=(-13, 6, 5), face=(6, -6, -7)),
            aa.Stance(f=989, torso=(-11, 5, 4), face=(5, -5, -6)),
        ],
        soft=1.05,
    )

def build(shot: Shot) -> None:
    s = shot.scene
    scene_cycles(s).max_bounces = 6
    scene_cycles(s).transparent_max_bounces = 16
    sd = dawn(plan11.SUN_B, glow=1.5, clouds=0.6)
    ls = sun((0, 0, 0), 5.0, "#FFE4BE", 0.015)
    ls.rotation_mode = "QUATERNION"
    ls.rotation_quaternion = (-sd).to_track_quat("-Z", "Y")
    at = ("X", "S", "u", "up", "ridge", "lip", "thick")
    hz = (420.0, 1.4, 0.9)
    _ = Stream(
        name="wave",
        pattern=C + "wave_{f:04d}.npz",
        mat=wave_mat("wave", plan11.HB, haze=hz, glow=1.25, veins=1.2, veil=1.0),
        attrs=at,
        frames=(F0, F1),
    )
    _ = Stream(
        name="near",
        pattern=C + "near_{f:04d}.npz",
        mat=wave_mat("near", plan11.HB, k=0.22, near=True, haze=hz),
        attrs=at,
        frames=(F0, F1),
        flip=True,
    )
    cam = camera((-8, -1, 0.6), lens=15, clip=6000)
    cam.rotation_mode = "QUATERNION"
    pq: Quaternion | None = None
    for f in range(F0 - 1, F1 + 2):
        m, ln = plan11.cam_b(f)
        m = Matrix(m.tolist())
        cam.location = m.translation
        q = m.to_quaternion()
        if pq is not None and pq.dot(q) < 0:
            q.negate()
        pq = q.copy()
        cam.rotation_quaternion = q
        lens(cam).lens = ln
        for k in ("location", "rotation_quaternion"):
            _ = cam.keyframe_insert(k, frame=f)
        _ = lens(cam).keyframe_insert("lens", frame=f)
    if "--nobody" in shot.args:
        _ = box("her", (0.28, 0.42, 1.72), emit("her", "#1A1210", 1.0), loc=(0, 0, 0.86))
        return
    from char.lib import face, toon

    _rig, _a = seq.heroine(
        shot=shot,
        key="S11B",
        act=act,
        wind=seq.wind_mix(
            [
                (920, "sea_breeze", (-0.30, -1, 0.08), 1.0),
                (958, "strong_side", (-0.32, -1, 0.10), 0.62),
                (967, "strong_side", (-0.32, -1, 0.10), 0.62),
                (972, "strong_side", (-0.36, -1, 0.04), 0.66),
                (984, "strong_side", (-0.42, -1, 0.04), 0.70),
            ]
        ),
        f0=F0,
        f1=F1,
        gain={"hair": Gain(swing=0.15, damp=2.2, flutter=0.3)},
        track={
            "blink": face.blinks([968.8]),
            "gaze_x": [(958, 0.10)],
            "gaze_y": [(958, -0.35)],
            "brow_angle": [(958, -0.30)],
        },
    )
    _ = toon.set_key(
        direction=(0.62, 0.42, -0.66), key="#EAF0E6", shade="#8295AC", level=1.02, rim=1.5, rim_col="#FFE6BE", line=0.8
    )

if __name__ == "__main__":
    S.run(build)
