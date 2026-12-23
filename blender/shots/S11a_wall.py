from __future__ import annotations

from types import ModuleType
from typing import TYPE_CHECKING, Final

from blender.lib.opus_lib import box, camera, emit, sun
from blender.lib.shot import R, Shot
from blender.lib.stream import Stream
from blender.shots import act_a as aa, seq
from blender.shots.bigsea import dawn, wave_mat
from common.bl import lens, scene_cycles
from fx import plan11

from mathutils import Matrix, Quaternion, Vector

if TYPE_CHECKING:
    from char.lib.anim import Actor

KIT: Final[ModuleType] = aa
S: Final[Shot] = Shot("S11", 924, 1013, spp=40)
CUT: Final[tuple[int, int]] = plan11.CUTS["A"]
F0: Final[int] = CUT[0]
F1: Final[int] = CUT[1]
S.only = set(range(F0, F1 + 1))
C: Final[str] = R + "/cache/s11/A/"

def act(actor: Actor) -> None:
    # she comes out of the turn of S10, gets her hand under the sea and lifts it
    aa.flowers_and_sea(actor, (0, 0), lambda t: Vector((0.3, -4.0, 1.6)))

def build(shot: Shot) -> None:
    s = shot.scene
    scene_cycles(s).max_bounces = 5
    scene_cycles(s).transparent_max_bounces = 16
    sd = dawn(plan11.SUN_A, glow=1.0, clouds=0.75)
    ls = sun((0, 0, 0), 6.5, "#FFE4BE", 0.02)
    ls.rotation_mode = "QUATERNION"
    ls.rotation_quaternion = (-sd).to_track_quat("-Z", "Y")
    at = ("X", "S", "u", "up", "ridge", "lip", "thick")
    _ = Stream(
        name="wave",
        pattern=C + "wave_{f:04d}.npz",
        mat=wave_mat("wave", plan11.HA, haze=(950.0, 1.5, 0.85), veil=0.85, strand=3.0),
        attrs=at,
        frames=(F0, F1),
    )
    _ = Stream(
        name="near",
        pattern=C + "near_{f:04d}.npz",
        mat=wave_mat("near", plan11.HA, k=0.30, near=True, haze=(950.0, 1.5, 0.85)),
        attrs=at,
        frames=(F0, F1),
        flip=True,
    )
    cam = camera((0, -12, 0.6), lens=20, clip=6000)
    cam.rotation_mode = "QUATERNION"
    pq: Quaternion | None = None
    for f in range(F0 - 1, F1 + 2):
        m, ln = plan11.cam_a(f)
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

    _rig, _a = seq.heroine(shot, "S11A", act, seq.wind_mix(aa.FS_WIND), F0, F1, pre=66)
    _ = toon.set_key(-sd, key="#FFE9CC", shade="#6E7F98", level=1.0, rim=1.6, rim_col="#FFE2B4", line=1.4)

if __name__ == "__main__":
    S.run(build)
