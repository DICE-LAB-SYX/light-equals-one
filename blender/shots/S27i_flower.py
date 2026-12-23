from __future__ import annotations

import math
from typing import Final

from blender.lib.opus_lib import aim, box, camera, lin, new_mat, world
from blender.lib.shot import Shot
from blender.shots import sea
from blender.shots.sea import X
from char.lib import anim, dyn, skirt24, toon
from char.lib.acting import Stroke
from char.lib.gain import Gain
from common import bl
from common.bl import material_cycles, put
from common.kinds import F64

import bpy
import numpy as np

S: Final[Shot] = Shot("S27", 2364, 2678, full=True, spp=48, mblur=True, shutter=0.10)
S.only = set(range(2645, 2656))
# the whip lies before the cut: in the picture she only turns out, so nothing smears
SPIN: Final[tuple[int, int]] = (2596, 2657)

def black_water(
    centre: tuple[float, float],
    first: int = 2578,
    every: float = 8.5,
    n: int = 9,
    scale: float = 1.55,
    pace: float = 1.6,
    amp: float = 0.35,
    rough: float = 0.014,
    wander: float = 0.09,
    line: float = 2.0,
    soft: float = 5.6,
    glow: float = 0.50,
) -> bpy.types.Object:
    """a black mirror under twenty-four lamps that hang in a circle 14 degrees off the zenith. Flat water does not
    find them, the flanks of the rings do: every ring draws itself as twenty-four thin glints, and glint behind glint
    they stand in twenty-four rays round her.
    One push of the foot every `every` frames, slow and wide enough that the eye sees each ring travel outwards.
    scale, pace: size and speed of the waves ; amp: steepness ; rough, wander: the breath of wind that breaks the
    glints and bends the circles ; line, soft: width of the bright core and of the glow round it in degrees"""
    m, nt, o_ = new_mat("RINGWATER")
    g = sea.G(nt)
    im = sea.ring_table()
    x, y, _ = g.sep(g.position())
    t_ = g.frame
    wob = g.noise(g.xyz(x * 1.1, y * 1.1, t_ * 0.01), 1.0, 2, 0.5, color=True)
    wx, wy, _ = g.sep(wob)
    x_, y_ = x - centre[0] + (wx - 0.5) * wander, y - centre[1] + (wy - 0.5) * wander
    r = g.max(g.sqrt(x_ * x_ + y_ * y_), 1e-3)

    def ring(k: int) -> X:
        age = (t_ - (first + every * k)) / 24.0
        red, _ = g.tex(im, r * (1.0 / (scale * sea.RING_R)), age * (pace / (math.sqrt(scale) * sea.RING_T)))
        return red * g.exp(g.max(age, 0.0) * -0.35) * g.smooth(age, 0.0, 0.15) * amp

    s = ring(0)
    for k in range(1, n):
        s = s + ring(k)
    s = s * (g.smooth(r, 1.1, 1.56) * -1.0 + 1.0)
    far = g.smooth(r, 0.98, 1.52) * -1.0 + 1.0  # far out the water is calm again
    e_ = 0.02

    def n1(a: X, b: X) -> X:
        return g.noise(g.xyz(a, b, t_ * 0.010), 1.7, 1.5, 0.45)

    n0 = n1(x, y)
    sx = s * x_ / r + (n1(x + e_, y) - n0) * (rough / e_)
    sy = s * y_ / r + (n1(x, y + e_) - n0) * (rough / e_)
    nrm = g.norm(g.xyz(sx * -1.0, sy * -1.0, 1.0))
    i_ = X(g, g.n("ShaderNodeNewGeometry").outputs["Incoming"], True)
    r_ = nrm * (g.dot(nrm, i_) * 2.0) - i_
    rx, ry, rz = g.sep(r_)
    a = g.m("ARCCOSINE", g.clamp(rz)) * (180 / math.pi)
    lamp = g.m("POWER", g.clamp(g.cos(g.atan2(ry, rx) * 24.0) * 0.5 + 0.5), 1.6)
    hot = g.exp(((a - 14.0) / line) * ((a - 14.0) / line) * -1.0) * lamp
    halo = g.exp(((a - 15.0) / soft) * ((a - 15.0) / soft) * -1.0) * (lamp * 0.8 + 0.2)
    e = g.add(
        a=g.emission(g.mixc((1.0, 0.36, 0.08, 1), (1.0, 0.72, 0.36, 1), far), hot * far * 1.9),
        b=g.emission((0.86, 0.30, 0.07, 1), halo * far * glow),
    )
    base = g.emission(lin("#0E0B0C"), 1.0)
    gl = g.n("ShaderNodeBsdfAnisotropic", distribution="BECKMANN")
    g.put((0.075, 0.066, 0.062), gl.inputs["Color"])
    g.put(0.10, gl.inputs["Roughness"])
    g.put(nrm, gl.inputs["Normal"])
    _ = nt.links.new(g.add(g.add(e, base), gl.outputs[0]), o_.inputs["Surface"])
    material_cycles(m).emission_sampling = "NONE"
    b = box("water", (14, 14, 0.01), m, loc=(centre[0], centre[1], -0.012))
    return b

def build(shot: Shot) -> None:
    rig = shot.cast()
    f0, f1 = 2584, 2660
    a_all = anim.Actor(rig)
    a_all.place((0, 0), yaw=0)
    _ = a_all.spin(*SPIN, turns=1.5, arms=False)
    _ = a_all.arm(
        sd="LR",
        fn=a_all.target((-0.22, 0.74, -0.24), (0.95, 0.0, -0.35), (-0.92, 0.36, -0.05), (-0.2, -0.95, 0.1)),
        start=2560,
        end=2580,
    )
    _ = a_all.hand("LR", "elegant", 2560, 2580)  # arms rounded before the breast as dancers turn
    for q, item in (("R", 0.0), ("L", 1.2)):
        # and they open with the flower, stamens in its heart
        _ = a_all.gesture(
            sd=q,
            keys=[
                Stroke(
                    f=2640 + item, at=(-0.22, 0.70, -0.20), el=(0.92, -0.05, -0.40), roll=6, flex=14, hand="elegant"
                ),
                Stroke(
                    f=2653 + item,
                    go=2643 + item,
                    at=(0.90, 0.26, 0.10) if q == "R" else (0.86, 0.40, 0.02),
                    via=[(0.10, 0.84, -0.06), (0.60, 0.70, 0.06)],
                    el=(0.36, -0.46, -0.81),
                    roll=-54,
                    flex=-16,
                    hand="open",
                    ant=0,
                    over=0.02,
                    drift=(0, -0.02, 0.05),
                ),
            ],
            start=2632,
            body=0.0,
            seed=int(item * 3),
        )
    _ = a_all.pose(2636, 2652, face=(-13, 0, 0), torso=(-6, 0, 0), e="sine")
    _ = a_all.bake(f0, f1)
    # hair: heavy and calm, so that it lies round her shoulders in one sweep; the skirt keeps the air under it until
    # the end
    w = dyn.spin(k=1.0, base=0.2, gust=0.3, wave=0.5, billow=9.0, lift=2.4, swirl=1.0)

    # the cushion of air under the skirt: it does not fall shut while she comes to rest, it stands open on the water
    def air(t: float, xs: F64) -> F64:
        r = xs * np.array([1.0, 1.0, 0.0])
        q = np.linalg.norm(r, axis=1, keepdims=True) + 0.05
        low = dyn.smooth((1.0 - xs[:, 2]) / 0.35)[:, None]
        k = dyn.ramp((t * 24 - 2628) / 14.0)
        return w(t, xs) + (r / q * 22.0 + np.array([0, 0, 11.0])) * k * low

    cloth = dyn.Cloth(
        wind=air,
        preroll=24,
        tip=0.30,
        gain={
            "hair": Gain(grav=5.5, wind=0.03, damp=2.4, visc=2.5, stiff=1.6, cohesion=3.0),
            "orn": Gain(grav=2.5, wind=0.1),
            "skirt": Gain(damp=1.3),
        },
        petals=False,  # the petals are drawn by bloom
    )
    _ = dyn.simulate(rig, f0, f1, cloth)
    skirt24.bloom(arch=0.075, shade=1.1, keys=[(2640, 0.60), (2645, 0.70), (2653, 1.0)])
    bg = world("#000000", 1.0)
    cam = camera((0, -2, 1), look=(0, 0, 1.4), lens=28)
    foot = (0.0, 0.0)
    _ = black_water(foot)

    for q in (2645, 2655):
        put(bg.inputs[0], lin("#0E0B0C"))
        _ = bg.inputs[0].keyframe_insert("default_value", frame=q)
        _ = toon.set_key(
            frame=q,
            direction=(0.34, 0.30, -0.89),
            key="#FFF3E4",
            shade="#B27C6A",
            rim=0.25,
            rim_col="#FFC586",
            level=1.0,
            line=0.9,
        )
    eye = bl.lens(cam)
    for q, height, roll in ((2645, 5.55, 0), (2655, 5.05, 0.30)):
        cam.location = (0, -0.02, height)
        _ = aim(cam, (0, 0, 0), roll)
        eye.lens = 50
        _ = cam.keyframe_insert("location", frame=q)
        _ = cam.keyframe_insert("rotation_quaternion", frame=q)
        _ = eye.keyframe_insert("lens", frame=q)

if __name__ == "__main__":
    S.run(build)
