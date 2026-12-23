from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Final

from blender.lib.opus_lib import camera
from blender.lib.shot import Shot
from blender.shots.sea import (
    WARM_DEEP,
    G,
    Waves,
    X,
    airlight,
    bank,
    card,
    heroine,
    light_mat,
    monolith,
    motes,
    night_mirror,
    rail,
    sea,
    seg_dist,
    set_interp,
    visible,
)
from char.lib import toon
from common.kinds import Point

if TYPE_CHECKING:
    from char.lib.anim import Actor
    from char.lib.dyn import Wind

    import bpy

S: Final[Shot] = Shot("S01", 0, 113, spp=64)
# claps in drive.json: 24.2 32.7 58.0 77.7 86.2   (lead notes 40.9 46.8 63.6 69.3 91.8, silence from 98)
# line | + sea | + woman | + breath of mist | everything, stays
ON: Final[list[tuple[int, int]]] = [(24, 29), (32, 46), (58, 69), (77, 82), (86, 115)]

def steps(vals: Sequence[float], off: float = 0.0) -> list[tuple[float, float]]:
    """constant keys: value per blink, `off` in the dark"""
    k: list[tuple[float, float]] = [(-10, off)]
    for (a, b), v in zip(ON, vals, strict=True):
        k += [(a, v), (b, off)]
    return k

def choreo(rig: bpy.types.Object) -> Actor:
    from char.lib import anim

    a = anim.Actor(rig, ground=-0.10)
    a.place((0, 0), yaw=180)
    _ = a.idle(0, style="calm")
    return a

def wind() -> Wind:
    from char.lib import dyn

    return dyn.sea_breeze((-1, -0.35, 0.05), k=0.8)

def build(shot: Shot) -> None:
    rig, _a = heroine(shot, choreo, 56, 114, wind)
    # one slow push along the axis: the woman grows, the tower does not
    cam = camera((0, -84, 0.8), lens=30)
    _ = rail(cam, lambda f: ((0, -82 + 45 * (f / 113), 0.80 - 0.12 * f / 113), 0, 0.245, 30), 0, 113)
    lm = light_mat("LIGHT", steps((1, 1, 1, 1, 1)), cam=1.5, scene=1.9, silk=(26, 7, 150))
    _ = monolith(lm)

    def near(g: G, x: X, y: X, _t: X) -> X:
        return g.smooth(g.sqrt(x * x + y * y), 4, 22, 0.08, 1)

    def short(g: G, x: X, y: X, _t: X) -> X:
        return g.smooth(g.sqrt(x * x + (y + 5.0) * (y + 5.0)), 5, 20, 0.14, 1)

    se = sea(
        cam=cam,
        f0=0,
        f1=113,
        waves=Waves(seed=7, amp=1.0, slow=0.75),
        hcam=0.8,
        calm=near,
        calm_short=short,
        half=0.66,
        tail=False,
    )
    visible(se, 32)

    def glow(g: G, xp: X, zp: X) -> X:
        return airlight(g, seg_dist(g, xp, zp, 0, 0, 300, 13))

    _ = night_mirror(1.15, wide=27.0, on=steps((0, 0.22, 0.30, 0.75, 1)))

    def lit(vals: Sequence[float]) -> Callable[[G], X]:
        return lambda g: g.keyed(steps(vals), "CONSTANT")

    def halo(g: G, x: X, _y: X, z: X) -> tuple[Point, X]:
        t = g.frame
        n = g.noise(g.xyz(x * 0.0045, t * 0.0011, z * 0.0075 - t * 0.0018), 1.0, 5, 0.55, w=t * 0.004, dist=0.5)
        den = g.smooth(n, 0.25, 0.78, 0.55, 1.30) * (0.42 + 0.75 * g.exp(z * (-1 / 60.0)))
        return WARM_DEEP, glow(g, x, z) * den * lit((0, 0.06, 0.06, 0.45, 0.66))(g)

    _ = card("HALO", halo, (0, 930, 400), (4600, 1700))
    for k, (y, h, d) in enumerate(((820, 46, 0.75), (560, 30, 0.55), (330, 20, 0.42), (170, 11, 0.30))):
        _ = bank(
            name=f"BANK{k}",
            y=y,
            height=h,
            density=d,
            scale=0.9 / h,
            drift=1.2 + k * 0.5,
            glow=glow,
            on=lit((0, 0.10, 0.10, 0.8, 1)),
            seed=k + 1.0,
            gain=1.25,
        )
    _ = motes(
        name="MOTE",
        cam=cam,
        f0=80,
        f1=113,
        n=260,
        on=lit((0, 0, 0, 0, 1)),
        strength=1.5,
        size=(0.0006, 0.0019),
        near=2.2,
        far=34,
    )
    for o in tree(rig):
        visible(o, 58)
    _ = toon.set_key((0, -1, -0.12), key="#FFF1DF", shade="#141212", rim=1.0, rim_col="#FFE9CF", line=0.45)
    lvl(steps((0, 0, 1, 1, 1)))

def tree(rig: bpy.types.Object) -> list[bpy.types.Object]:
    return [rig, *rig.children_recursive]

def lvl(keys: Sequence[tuple[float, float]]) -> None:
    """emission of the cel shader: nothing in the dark"""
    k = toon.key_light()
    for f, v in keys:
        k["level"] = float(v)
        _ = k.keyframe_insert('["level"]', frame=f)
    set_interp(k, "CONSTANT")

if __name__ == "__main__":
    S.run(build)
