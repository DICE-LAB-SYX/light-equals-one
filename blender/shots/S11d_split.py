from __future__ import annotations

from types import ModuleType
from typing import TYPE_CHECKING, Final

from blender.lib.opus_lib import box, camera, emit, sun
from blender.lib.shot import R, Shot
from blender.lib.stream import Stream
from blender.shots import act_a as aa, seq
from blender.shots.bigsea import dawn, wave_mat
from blender.shots.ndsl import G, X, shader
from common.bl import lens, scene_cycles
from fx import plan11

from mathutils import Matrix, Quaternion, Vector

if TYPE_CHECKING:
    from char.lib.anim import Actor

KIT: Final[ModuleType] = aa
S: Final[Shot] = Shot("S11", 924, 1013, spp=40)
CUT: Final[tuple[int, int]] = plan11.CUTS["D"]
F0: Final[int] = CUT[0]
F1: Final[int] = CUT[1]
S.only = set(range(F0, F1 + 1))
C: Final[str] = R + "/cache/s11/D/"

def act(actor: Actor) -> None:
    """The sea stands over her. She sinks, the baton falls back behind her, and then the whole of her goes up in one
    line: heel, hip, shoulder, hand, light. On the beat (991) she is the upright stroke, and the stroke in the sky is
    hers.
    The blow runs over her, she gives a hand's breadth and stands; on the next beat (1003) she walks into the gap."""
    aa.own(actor)
    actor.place((0, 0), 180)
    actor.poise("R", fwd=0.05, toe=16)
    aa.step(actor, "L", (0, 0.24), 180, 994.5, 1003, fwd=0.075, wide=0.006, h=0.05, settle=7)
    actor.step("R", 1005.5, 1014.5, *actor.stand("R", Vector((0, 0.24, 0)), 180, 0.004, 0.02), h=0.04)
    aa.flow(
        actor=actor,
        keys=[
            aa.Stance(f=968, side=0.018, up=-0.004, hips=(0, 3, 2), torso=(-3, -2, -3), face=(-9, 0, 3)),
            aa.Stance(f=979, side=0.014, up=-0.012, hips=(1, 2, -2), torso=(0, 0, -8), face=(-8, 1, 4)),
            aa.Stance(
                f=984.6, side=-0.030, fwd=-0.018, up=-0.062, hips=(7, -3, -12), torso=(9, -7, -17), face=(-13, 3, 16)
            ),
            aa.Stance(f=988, side=-0.010, fwd=0.004, up=-0.026, hips=(3, -3, 0), torso=(1, -1, -4), face=(-11, 1, 6)),
            aa.Stance(f=991.2, side=0.016, fwd=0.018, up=0.034, hips=(-2, -2, 8), torso=(-9, 3, 7), face=(-13, 0, -4)),
            aa.Stance(
                f=994.6, side=0.010, fwd=-0.016, up=0.004, hips=(-1, -1, 5), torso=(-13, 3, 6), face=(-4, -1, -4)
            ),
            aa.Stance(f=1000, side=0.010, fwd=0.004, up=-0.020, hips=(2, 0, 3), torso=(-5, 3, 4), face=(-9, 0, -2)),
            aa.Stance(f=1004, up=-0.026),
            aa.Stance(f=1014, side=-0.010, fwd=0.010, up=-0.006, hips=(1, -2, -2), torso=(-7, 4, 5), face=(-12, -1, 0)),
        ],
        soft=1.15,
    )
    fx = aa.Trim()
    _ = aa.arm(
        actor=actor,
        sd="R",
        keys=[
            aa.Reach(f=960, at=(0.34, 0.16, -0.90), el=(0.45, -0.80, -0.35), roll=10, flex=6, dev=-14),
            aa.Reach(f=978, at=(0.40, 0.10, -0.88)),
            aa.Reach(f=984.2, at=(0.62, -0.40, -0.62), el=(0.55, -0.60, -0.55), roll=4, flex=0, dev=-20),
            aa.Reach(f=987.2, at=(0.95, -0.13, -0.03), el=(0.30, -0.60, -0.74), roll=10),
            aa.Reach(f=989.2, at=(0.68, -0.01, 0.69), el=(0.62, -0.55, -0.56), roll=20, dev=-22),
            aa.Reach(f=991, at=UP, el=(0.85, -0.45, -0.28), roll=30, flex=0, dev=-24),
            aa.Reach(f=994.4, at=(UP[0] + 0.03, UP[1] - 0.05, UP[2] - 0.03), flex=-3),
            aa.Reach(f=1000, at=(UP[0] + 0.05, UP[1], UP[2] - 0.03), flex=0),
            aa.Reach(f=1016, at=(UP[0] + 0.16, UP[1] + 0.05, UP[2] - 0.08)),
        ],
        soft=0.75,
        drag=0.8,
        breath=0.5,
        fix=fx,
    )
    _ = actor.hand("R", "baton", -1e9, 850)
    _ = aa.arm(
        actor=actor,
        sd="L",
        keys=[
            aa.Reach(f=960, at=(0.32, 0.02, -0.91), el=(0.55, -0.75, -0.30), roll=14, flex=8),
            aa.Reach(f=985, at=(0.40, 0.30, -0.80), roll=30, flex=14),
            aa.Reach(f=991.5, at=(0.56, -0.34, -0.68), el=(0.55, -0.70, -0.40), roll=26, flex=-6),
            aa.Reach(f=996, at=(0.66, -0.30, -0.62), flex=-14),
            aa.Reach(f=1014, at=(0.50, -0.08, -0.83), flex=0),
        ],
        soft=1.3,
    )
    _ = actor.hand("L", "court", -1e9, 850)
    _ = actor.hand("L", "open", 986, 992)
    _ = actor.hand("L", "elegant", 998, 1006)
    _ = actor.look(Vector((0, 60, 24)), 930, 950, w=0.55)
    _ = aa.aim(
        actor=actor,
        sd="R",
        fix=fx,
        frames=[
            (990.4, (0, 0.02, 1)),
            (992, (0, 0, 1)),
            (995, (0.02, -0.06, 1)),
            (999, (0, 0, 1)),
            (1006, (-0.02, 0.02, 1)),
            (1015, (-0.06, 0.05, 1)),
        ],
        ease_in=5.0,
    )

UP: Final[tuple[float, float, float]] = (
    0.045,
    0.09,
    0.985,
)  # straight over her shoulder: x of the hand = x of the stroke

def stroke() -> None:
    """the line of light that parts the water: thin and white at first, then the sun itself stands in the gap"""
    m, g, done = shader("STROKE")
    fr = g.frame()
    _ = g.geo("Position")
    a = g.step(990.2, 991.0, fr) * g.step(1006.0, 994.0, fr)
    _ = done(
        g.addsh(
            a=g.transparent(),
            b=g.emission((1.0, 0.93, 0.80, 1), a * (5.0 + 20.0 * g.exp(g.max(fr - 991.0, 0.0) * -0.55))),
        )
    )
    b = box("STROKE", (1, 0.4, 460), m, loc=(0.16, 36.0, 0), origin="bottom")
    b.visible_shadow = False
    for f in range(F0 - 1, F1 + 2):
        b.scale = (0.55 * (1 + 2.2 * max(0.0, 1 - (f - 991) / 3.0) * (f >= 991)), 1, 1)
        _ = b.keyframe_insert("scale", frame=f)

def side(g: G, x: X) -> X:
    """thickness of the wave beside the cut, as fx/s11.py cleave() writes it: here the sun comes in from the side, at
    every height"""
    f = g.frame()
    gl = (1.0 - g.exp(g.max(f - 992.0, 0.0) * (-1 / 5.4))) * 27.0
    gr = (1.0 - g.exp(g.max(f - 994.3, 0.0) * (-1 / 7.6))) * 21.0
    gp = g.mix(gl, gr, x > 0.0)
    return 0.03 + g.abs(x) / 26.0 + (1.0 - g.min(gp / 6.0, 1.0)) * 9.0

def dull(g: G, x: X) -> X:
    """the sun mirrored in the foot of the cliffs would stand there like an eye on each side: no mirror beside the
    cut, once it is open"""
    return 1.0 - (1.0 - g.step(10.0, 60.0, g.abs(x))) * g.step(991.5, 996.0, g.frame()) * 0.93

def build(shot: Shot) -> None:
    s = shot.scene
    scene_cycles(s).max_bounces = 5
    scene_cycles(s).transparent_max_bounces = 16
    sd = dawn(plan11.SUN_D, glow=1.35, clouds=0.65)
    ls = sun((0, 0, 0), 8.0, "#FFE4BE", 0.012)
    ls.rotation_mode = "QUATERNION"
    ls.rotation_quaternion = (-sd).to_track_quat("-Z", "Y")
    at = ("X", "S", "u", "up", "ridge", "lip", "thick")
    hz = (1100.0, 1.5, 0.8)
    _ = Stream(
        name="wave",
        pattern=C + "wave_{f:04d}.npz",
        mat=wave_mat("wave", plan11.HD, haze=hz, edge=side, veil=0.85, strand=2.0, gloss=dull, foot=0.0),
        attrs=at,
        frames=(F0, F1),
        cut=1399,
    )
    _ = Stream(
        name="near",
        pattern=C + "near_{f:04d}.npz",
        mat=wave_mat("near", plan11.HD, k=0.30, near=True, haze=hz),
        attrs=at,
        frames=(F0, F1),
        flip=True,
    )
    cm = wave_mat(
        name="cut",
        hs=plan11.HD,
        k=0.62,
        haze=hz,
        glow=1.15,
        hang=False,
        veil=0.95,
        strand=2.0,
        rough=0.30,
        gloss=lambda _g, _x: 0.04,
        foot=0.0,
    )
    _ = Stream("cutl", C + "cutl_{f:04d}.npz", cm, at, frames=(F0 + 1, F1))
    _ = Stream("cutr", C + "cutr_{f:04d}.npz", cm, at, frames=(F0 + 1, F1), flip=True)
    stroke()
    cam = camera((0, -8, 0.6), lens=18, clip=6000)
    cam.rotation_mode = "QUATERNION"
    pq: Quaternion | None = None
    for f in range(F0 - 1, F1 + 2):
        m, ln = plan11.cam_d(f)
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
        _ = box("her", (0.42, 0.28, 1.72), emit("her", "#1A1210", 1.0), loc=(0, 0, 0.86))
        return
    from char.lib import toon

    rig, _a = seq.heroine(
        shot=shot,
        key="S11D",
        act=act,
        wind=seq.wind_mix(
            [
                (940, "sea_breeze", (0.1, -1, 0.1), 1.0),
                (991, "sea_breeze", (0.1, -1, 0.02), 1.0),
                (994, "storm", (0.62, -0.80, -0.10), 0.42),
                (1004, "strong_side", (0.80, -0.60, -0.02), 0.55),
            ]
        ),
        f0=F0,
        f1=F1,
    )
    from blender.lib import baton

    # longer than elsewhere: the stroke in her hand answers the one in the sky
    _ = baton.hold(rig, "R", length=0.62 + baton.BELOW, power=8.0, paper=1.5, min_px=3.0)
    for f, sh, r, k in (
        (990, "#55657C", 0.55, "#DCEBE6"),
        (992, "#7F8794", 1.5, "#FFF3DE"),
        (1000, "#5C6474", 1.35, "#FFE9C8"),
        (1014, "#5C6474", 1.25, "#FFE9C8"),
    ):
        _ = toon.set_key(-sd, key=k, shade=sh, level=1.0, rim=r, rim_col="#FFE8C2", line=1.0, frame=f)

if __name__ == "__main__":
    S.run(build)
