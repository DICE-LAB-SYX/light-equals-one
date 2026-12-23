from __future__ import annotations

import math
from typing import Final

from blender.lib.opus_lib import area, camera, lin, sun
from blender.lib.shot import Shot
from blender.shots import window2d
from blender.shots.ndsl import G
from blender.shots.window import HERO, WIN, Projector, cam_key, haze, linear, puffs, rose_window
from common.bl import put, tree, world

from mathutils import Vector

S: Final[Shot] = Shot("S27", 2364, 2678, full=True, spp=48, vol_bounces=0, mblur=True, shutter=0.45)
S.only = set(range(2578, 2589))
LOCK: Final[int] = 2583

def build(_shot: Shot) -> None:
    ws = rose_window("one_dark", gain=1.05, see=0.30)
    ws.retint(HERO, "#FFB648")
    nt = tree(world())
    nt.nodes.clear()
    o = nt.nodes.new("ShaderNodeOutputWorld")
    g = G(nt)
    dz = g.geo("Incoming").z * -1.0
    c = g.mix(lin("#8FB9D6"), lin("#1F5C94"), g.step(-0.05, 0.50, dz))
    cl = g.step(0.46, 0.62, g.noise(g.geo("Incoming") * (1.0, 1.0, 2.6), 2.1, 6, 0.6))
    c = g.mix(c, lin("#F4EFE6"), cl * 0.45)
    b = g.node("ShaderNodeBackground")
    g.put(b.inputs[0], c)
    put(b.inputs[1], 0.62)
    _ = nt.links.new(b.outputs[0], o.inputs[0])
    i = HERO
    for f, a_, fl, ga in (
        (2570, 0, 0, 0.55),
        (LOCK - 1, 0, 0, 0.55),
        (LOCK, 0.34, 1.0, 1.5),
        (LOCK + 1, 0.80, 1.0, 3.0),
        (LOCK + 2, 1.0, 0.70, 2.6),
        (LOCK + 5, 1.0, 0.15, 1.9),
    ):
        ws.key(i, f, amber=a_, flash=fl, gain=ga, red=0.0)
    for k in range(128):
        if k != i:
            for f, ga in ((LOCK - 1, 1.05), (LOCK + 1, 1.55), (LOCK + 5, 1.25)):
                # the ivory of the heart stays below the last pane
                ws.key(k, f, gain=ga * (1.0 if k < window2d.PETALS else 0.42))
    ws.fly(i, LOCK, (1.55, -4.2, -1.5), (34, -24, -20), 10, arc=0.25, recoil=0.05)
    _ = puffs(ws, [(i, LOCK, 2.6)], n=170, size=(0.003, 0.020), speed=3.6, life=16, color="#FFE2A8", gain=2.4)
    # the light behind the glass: a shaft of the open field before, a burst of the lit pane after the lock
    one = window2d.rays(i)
    cs = ws.at(i)
    src = cs + Vector((0.25, 6.5, 0.6))

    def on(f: int) -> float:
        return 0.0 if f < LOCK else 1.0 + 1.6 * math.exp(-(f - LOCK) / 2.0)

    _ = Projector(
        window=ws,
        src=src,
        picture=one,
        power=12.0,
        gain=on,
        f0=2577,
        f1=2589,
        radius=0.02,
        on="haze",
        name="BURST",
        cone=1.3,
        aim=cs,
    )
    _ = haze(
        size=(40, 17.6, 40),
        loc=(0, WIN[1] - 9.0, WIN[2] + 8),
        far=900,
        level=0.02,
        color="#C98A4A",
        scatter=0.012,
        aniso=0.35,
        tint="#FFE9C4",
    )
    su = sun((math.radians(58), 0, math.radians(-32)), 1.5, "#FFE7C2", angle=0.03)
    su.visible_volume_scatter = False
    for a_ in (
        area(cs + Vector((3.5, -6, 3.0)), cs, 1.2, 260, "#FFF2DC"),
        area(cs + Vector((-4.5, -5, -1.5)), cs, 0.5, 120, "#FFD9A0"),
    ):
        a_.visible_volume_scatter = False
    cam = camera((0, 0, 0), lens=44, fstop=0.16, focus=5)
    for f in range(2576, 2591):
        u = (f - 2578) / 10
        k = math.exp(-max(0, f - LOCK) / 2.0) * (f >= LOCK)
        ls, t, up_ = ws.view(
            i=i,
            dist=7.6 - 0.7 * u + 0.22 * k,
            side=-1.9 + 0.6 * u,
            rise=-2.3 + 0.25 * u,
            look=(0.05 + 0.04 * k * math.sin(f * 2.3), -0.42 + 0.045 * k * math.cos(f * 2.9)),
            roll=-6 + 3.2 * u + 1.2 * k,
        )
        cam_key(cam, f, ls, t, up_, focus=7.6 - 0.7 * u)
    linear(cam)

if __name__ == "__main__":
    S.run(build)
