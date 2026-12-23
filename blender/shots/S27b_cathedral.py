from __future__ import annotations

from collections.abc import Iterable
import hashlib
import inspect
import math
import os
from typing import Final, final, override

from blender.lib import opus_lib
from blender.lib.kit import cursor_sun, pose_sun
from blender.lib.opus_lib import add_node, area, box, camera, connect, emit, lin, new_mat, obj, spot, world
from blender.lib.shot import R, Shot
from blender.shots import S07 as P7, cathedral, lod, sea, water_fx
from blender.shots.S08 import cut_keys, fr, only, point_of, sole_hits
from blender.shots.cathedral import materials, ray, rise
from blender.shots.nx import NX
from blender.shots.once import once
from blender.shots.window import haze
from char.lib import anim, dyn, gait, toon
from char.lib.anim import Actor
from char.lib.dyn import Air
from common import bl
from common.bl import material_cycles, picked, put, tree
from common.kinds import F64, Vec, xyz
from common.say import say

import bpy
from mathutils import Quaternion, Vector
import numpy as np

S: Final[Shot] = Shot(
    id="S27",
    f0=2364,
    f1=2678,
    full=True,
    spp=64,
    vol_bounces=0,
    bounces=6,
    mblur="--nomb" not in opus_lib.args(),
    shutter=0.34,
)
S.only = set(range(2375, 2409))
CUT: Final[list[int]] = [2375, 2386, 2398, 2409]
CY: Final[float] = 125.0
# her heel touches the water in the first image of the third cut (1.5 frames after the step begins to carry)
STEP0: Final[float] = 2329.70

def her_y(f: float) -> float:
    return CY + P7.V0 * (f - 2380)

def act(actor: Actor) -> None:
    # one step on every beat; the sixth, with the right foot, is the one we see
    _ = actor.walk(
        path=[(0, her_y(STEP0)), (0, her_y(STEP0 + 11.25 * 8))],
        start=STEP0,
        end=STEP0 + 11.25 * 8,
        first="L",
        run_in=True,
        stop=False,
    )

def gust() -> Air:
    """sea breeze; when the heel strikes, the air it pushes away lifts the hem all round"""
    base = dyn.sea_breeze((0.15, -1, 0.03))

    def w(t: float, xs: F64) -> F64:
        f = t * 24
        a = base(t, xs)
        u = f - 2396.2
        if u <= 0:
            return a
        k = (1 - math.exp(-u / 0.9)) * math.exp(-max(0.0, u - 4.0) / 5.0)
        r = (xs - np.array([0, her_y(f), 0])) * np.array([1.0, 1.0, 0.0])
        q = np.linalg.norm(r, axis=-1, keepdims=True) + 0.06
        low = dyn.smooth((0.86 - xs[..., 2]) / 0.50)[..., None]
        return a + (r / q * 19.0 + np.array([0, 0, 27.0])) * k * low

    return w

def her(shot: Shot) -> tuple[bpy.types.Object, Actor]:
    d = R + "/shots/_cache/S27b"
    os.makedirs(d, exist_ok=True)
    rig = shot.cast()
    a = anim.Actor(rig)
    act(a)
    src = os.path.getmtime(R + ("/char/proxy.blend" if shot.proxy else "/char/claude.blend"))
    own = repr((CY, STEP0)) + "".join(map(inspect.getsource, (her_y, act, gust)))
    h = hashlib.md5((own + str(int(src)) + anim.version()).encode()).hexdigest()[:8]
    p = f"{d}/her_{h}.blend"

    def bake() -> None:
        _ = a.bake(2333, 2412)
        _ = dyn.bake(rig, 2373, 2411, wind=gust(), gain=gait.CLOTH, preroll=38)

    with once(p):
        P7.remembered(rig, p, "--rebake" in shot.args, "HER_S27b", bake)
    return rig, a

def never(objs: Iterable[bpy.types.Object], a: int, b: int) -> None:
    for o in objs:
        for f, v in ((0, False), (a, True), (b, False)):
            o.hide_render = v
            _ = o.keyframe_insert("hide_render", frame=f)

@final
class Burst(water_fx.Crown):
    """the crown of S08, thrown up twice as hard: its wall gets thin and tears open while it falls back"""

    @override
    def mesh(self, t: float) -> F64:
        p_all = super().mesh(t)
        n = self.ns * self.nq
        a, b = p_all[:n].copy(), p_all[n : 2 * n].copy()
        m = (a + b) / 2
        i, j = np.meshgrid(np.arange(self.ns), np.arange(self.nq) / self.nq)
        ph = i / self.ns * 2 * np.pi
        q = (
            0.5
            + 0.22 * np.sin(ph * 7 + j * 5.0)
            + 0.18 * np.sin(ph * 16 - j * 9.0 + 1.0)
            + 0.14 * np.sin(ph * 31 + j * 14.0 + 2.0)
        )
        k = (
            np.clip(
                (1.12 - np.clip((t - 0.10) / 0.15, 0, 2) * (0.35 + 1.05 * q) * (0.55 + 0.75 * j)) * 5.0, 0, 1
            ).ravel()[:, None]
            * 1.7
        )
        p_all[:n], p_all[n : 2 * n] = m + (a - m) * k, m + (b - m) * k
        fall = max(0.0, t - 0.17)
        p_all[:, 2] -= np.maximum(p_all[:, 2], 0) * min(1.0, fall * 2.6) * 0.75
        return p_all

def look(a: Vector, b: Vector, roll: float = 0.0) -> Quaternion:
    return (b - a).to_track_quat("-Z", "Y") @ Quaternion((0, 0, 1), math.radians(roll))

def build(shot: Shot) -> None:
    sc = shot.scene
    sc.render.motion_blur_position = "START"
    _rig, a_all = her(shot)
    m_ = materials()
    cam = camera((0, 0, 0), rot=(0, 0, 0), fstop=4, focus=5)
    cam.rotation_mode = "QUATERNION"
    _ = lod.fine([(2370, False), (2398, True)])  # a dot from above, then close

    def shoot(f: float, loc: Vec, q: Quaternion, lens: float, fstop: float, focus: float) -> None:
        data = bl.lens(cam)
        cam.location = xyz(loc)
        cam.rotation_quaternion = q
        data.lens = lens
        data.dof.aperture_fstop = fstop
        data.dof.focus_distance = focus
        for p in ("location", "rotation_quaternion"):
            _ = cam.keyframe_insert(p, frame=f)
        _ = data.keyframe_insert("lens", frame=f)
        for p in ("aperture_fstop", "focus_distance"):
            _ = data.dof.keyframe_insert(p, frame=f)

    # ================= 1  chain mail of foam: the true plan of the nave, two rows of piers and the aisles
    ring = [
        (
            s_ * x_,
            k * 15.0,
            2373.9 + abs(k) * 1.55 + (0.0 if x_ < 20 else 3.4) + (0.25 if s_ < 0 else 0.0),
            1.0 if x_ < 20 else 0.62,
        )
        for x_ in (13.0, 28.0)
        for s_ in (-1, 1)
        for k in range(-4, 5)
    ]
    ev: list[list[float]] = []
    so: list[list[float]] = []
    one: list[bpy.types.Object] = []
    piers = [cathedral.column(v=q) for q in range(3)]
    b_ = cathedral.MB()
    b_.solid(cathedral.lathe([(0, 2.0), (0.10, 2.0), (0.14, 1.9)], 64), 0)
    v_, f_ = cathedral.flower(1.82, 0.16)
    _ = b_.add(v_ + np.array([0, 0, 0.12]), f_, 1)
    b_.solid(cathedral.lathe([(0.0, 2.06), (0.12, 2.06), (0.12, 1.98)], 64), 1)
    fl_ = b_.mesh("top_flower", [m_.black, m_.gold])
    for n, (x, dy_, f0, st) in enumerate(ring):
        y = CY + dy_
        a = 0.0 if x > 0 else math.pi
        ev.append([f0, x, y, 2.36, st])
        so.append([x, y, 2.36, f0 + 6])
        o = obj(f"top_col{n}", piers[n % 3], loc=(x, y, -60), rot=(0, 0, a))
        one.append(o)
        o["glow"] = 0.12
        o["wet"] = 1.0
        t_ = obj(f"top_fl{n}", fl_, loc=(0, 0, 44.0), parent=o)
        t_["glow"] = 0.16
        t_["wet"] = 0.8
        one.append(t_)
        for f in [2368 + 0.5 * q for q in range(38)]:
            o.location = (x, y, cathedral.Z0_ - 47.5 * (1 - rise(f - f0)))
            _ = o.keyframe_insert("location", frame=f)
        one += water_fx.eruption(f0, (x, y), "column", seed=n)
    wet = (water_fx.simulate(R + "/shots/_cache/S27b/top", ev, so, 2368, 2388, calm=(0.0, 0.01)), 2368, 2388)
    water = cathedral.sea_obj(water=wet)
    water["swell"] = 1.0
    one += [water, bpy.data.objects["SEABED"]]
    foot = next(p.pos for q in "LR" for p in a_all.plants[q] if abs(p.t - STEP0 - 11.25 * 4) < 0.1)
    rg = water_fx.step_rings(
        steps=[(2375, (0, foot.y)), (2379.5, (0, foot.y))], power=9.0, rs=11.5, tau=0.30, w=0.10, life=0.9
    )
    one += rg
    only(one, 2374, 2386)
    top = ray((0.66, -0.46, -0.59), 6.4, "#FFE2BC", 0.02, False)
    # the light comes in low and models the shafts; mist on the sea swallows their feet: forty-four metres of air, not
    # a toy
    fl = ray((-0.5, 0.7, -0.5), 0.55, "#8FA0C8", 0.4, False)
    mist = haze((420, 420, 38), (0, CY, 18), far=24.0, level=0.062, color="#6E5C4C", top=33.0)
    mist.name = "TOPMIST"
    only([top, fl, mist], 2370, 2386)
    for f in fr(2375, 2386):
        u = (f - 2375) / 11
        e = 1 - (1 - u) ** 2
        shoot(f, (0, CY + 1.5, 104 - 10 * e), Quaternion((0, 0, 1), math.radians(57 + 15 * u)), 32.5, 8, 96)
    # ================= 2  the banner
    b0 = Vector((0, 120, 90))
    b = cathedral.thrown_banner("SNAP27", m_.ban_black, b0, 2386.7, punch=1.7)
    dr = water_fx.shed(
        name="snap27",
        f0=2386,
        loc=b0 + Vector((0, -0.3, -3.0)),
        size=(4.4, 4.4),
        speed=(3.0, 18.0),
        tau=(0.12, 0.35),
        n=2600,
        rad=(0.0024, 0.011),
        life=(0.25, 0.7),
        seed=18,
        lead=0.9,
        mat=water_fx.m_drop(),
    )
    sun_m = emit("sun27", "#FFE9CB", 5.0)
    material_cycles(sun_m).emission_sampling = "NONE"
    pe = b0 + Vector((-0.65, -4.85, -4.65))
    dr_ = (b0 + Vector((0, -0.1, -3.05)) - pe).normalized()
    scs = pe + dr_ * 90
    # behind it only golden haze and upright strokes of stone, out of focus. No rays here: sixteen rays behind a
    # banner would read as a flag
    sk, nt, o_ = new_mat("sky27")
    x = NX(nt)
    ps = x(nt.nodes.new("ShaderNodeNewGeometry").outputs["Position"])
    q_ = ps - x.vec(*scs)
    d = x.len(q_ * (1.0, 1.0, 0.72))
    e_ = add_node(nt, "ShaderNodeEmission")
    connect(nt, x.col(lin("#F4B163"), lin("#2B140C"), x.smooth(4.0, 74.0, d)).s, e_.inputs[0])
    connect(nt, x.mix(1.35, 0.75, x.smooth(0.0, 60.0, d)).s, e_.inputs[1])
    connect(nt, e_.outputs[0], o_.inputs["Surface"])
    material_cycles(sk).emission_sampling = "NONE"
    card = box("card27", (900, 0.1, 900), sk, loc=scs + dr_ * 6)
    card.rotation_mode = "QUATERNION"
    card.rotation_quaternion = (-dr_).to_track_quat("-Y", "Z")
    behind = (
        *((-11.5, 17), (10.6, 15), (-19.5, 30), (17.5, 27), (-13.5, 44)),
        *((14.8, 46), (-27.0, 40), (26.0, 38), (-5.5, 60), (6.8, 62)),
    )
    back = [
        obj(f"back27_{n}", piers[n % 3], loc=(b0.x + x_, b0.y + y_, b0.z - 24.0), scale=(1.0, 1.0, 1.15))
        for n, (x_, y_) in enumerate(behind)
    ]
    s1 = spot(b0 + Vector((-5.0, -8.0, 2.0)), b0 + Vector((0.2, 0, -3.1)), 4200, 0.55, 0.6, "#FFE2B8", 0.5)
    s2 = spot(b0 + Vector((6.5, -5.0, -7.5)), b0 + Vector((0, 0, -3.1)), 1500, 0.6, 0.6, "#FFC68A", 0.5)
    only([b, dr, *back, card, s1, s2], 2386, 2398)
    for f in fr(2386, 2398):
        u = (f - 2386) / 12
        e = 1 - (1 - u) ** 2.4
        p = b0 + Vector((-0.9 + 0.25 * e, -3.9 - 0.95 * e, -4.9 + 0.25 * e))
        shoot(
            f=f,
            loc=p,
            q=look(p, b0 + Vector((0.05, -0.1, -3.0)), -6 + 4 * e),
            lens=30 - 2 * e,
            fstop=3.2,
            focus=(b0 + Vector((0, -0.2, -3.0)) - p).length,
        )
    # ================= 3  her heel comes down on golden water. Low, a hand's breadth above the knee of the rings,
    # against the sun: boot, crown, rings, hem - nothing else
    nm = max(("sk_soleL", "sk_soleR"), key=lambda n: point_of(n, 2399).y)
    f0s = point_of(nm, 2401)
    f0s = Vector((f0s.x, f0s.y, 0))
    b0_ = point_of("sk_soleL" if nm == "sk_soleR" else "sk_soleR", 2390)
    ball, heel = sole_hits(nm, f0s, 2397, 2402)
    say("SOLE", nm, f0s, "heel", round(heel.t, 2), "ball", round(ball.t, 2))
    v_ = Vector((1.02, 0.62, 0)).normalized()
    p0 = f0s + v_ * 1.17 + Vector((0, 0, 0.235))
    sd = (-v_ - Vector((v_.y, -v_.x, 0)) * 0.37).normalized()
    # where the light comes from
    sun_dir = (sd * math.cos(math.radians(8.5)) + Vector((0, 0, math.sin(math.radians(8.5))))).normalized()
    # water: a mirror bent by the dispersion rings of sea.py, by the last step of the other foot and by a breath of wind
    wm, nt, o_ = new_mat("GOLDWATER")
    g = sea.G(nt)
    im = sea.ring_table()
    ps = g.position()
    x, y, _ = g.sep(ps)
    ts = g.frame
    wob = g.noise(g.xyz(x * 2.1, y * 2.1, ts * 0.02), 1.0, 2, 0.5, color=True)
    wx, wy, _ = g.sep(wob)
    xs, ys = x + (wx - 0.5) * 0.075, y + (wy - 0.5) * 0.075

    def step(
        t0: float, at: tuple[float, float], k: float, wide: float, pace: float, before: tuple[sea.X, ...]
    ) -> tuple[sea.X, sea.X, sea.X]:
        """slope across and along and the light of the rings of one step, on top of the steps before"""

        def plus(i: int, q: sea.X) -> sea.X:
            return before[i] + q if before else q

        dx, dy = xs - at[0], ys - at[1]
        r = g.max(g.sqrt(dx * dx + dy * dy), 1e-3)
        age = (ts - t0) / 24.0
        red, hgt = g.tex(im, r * (1.0 / (wide * sea.RING_R)), age * (pace / (math.sqrt(wide) * sea.RING_T)))
        on = g.exp(g.max(age, 0.0) * -1.1) * g.smooth(age, 0.0, 0.05) * k
        q = red * on * 0.42
        across = plus(0, q * dx / r)
        along = plus(1, q * dy / r)
        return across, along, plus(2, g.smooth(hgt * on, 0.10, 0.85) * g.exp(r * -1.3))

    waves = step(heel.t, (f0s.x + heel.middle[0], f0s.y + heel.middle[1]), 0.9, 0.62, 4.6, ())
    waves = step(ball.t, (f0s.x + ball.middle[0], f0s.y + ball.middle[1]), 1.25, 0.80, 4.6, waves)
    sx, sy, lum = step(heel.t - 11.25, (b0_.x, b0_.y - 0.07), 0.55, 0.8, 3.2, waves)
    e_ = 0.012

    def n1(a: sea.X, b: sea.X) -> sea.X:
        return g.noise(g.xyz(a * 1.0, b * 1.7, ts * 0.012), 4.2, 3, 0.5)

    n0 = n1(x, y)
    rc = g.sqrt((x - f0s.x) * (x - f0s.x) + (y - f0s.y) * (y - f0s.y))
    cz = g.smooth(rc, 0.25, 2.2, 0.16, 1.0) * (0.034 / e_)
    sx = sx + (n1(x + e_, y) - n0) * cz
    sy = sy + (n1(x, y + e_) - n0) * cz  # calm where she stands, so that the rings are the only thing that moves there
    nrm = g.norm(g.xyz(sx * -1.0, sy * -1.0, 1.0))
    i_ = sea.X(g, g.n("ShaderNodeNewGeometry").outputs["Incoming"], True)
    fs = g.clamp(0.03 + 0.97 * g.m("POWER", 1.0 - g.max(g.dot(nrm, i_), 0.0), 4.2))
    gl = g.n("ShaderNodeBsdfAnisotropic", distribution="BECKMANN")
    g.put(g.xyz(fs, fs * 0.97, fs * 0.92), gl.inputs["Color"])
    g.put(0.045, gl.inputs["Roughness"])
    g.put(nrm, gl.inputs["Normal"])
    body_ = g.emission((0.030, 0.017, 0.012, 1), 1.0)
    _ = nt.links.new(
        g.add(g.add(gl.outputs[0], body_), g.emission((1.0, 0.62, 0.28, 1), lum * 0.9)), o_.inputs["Surface"]
    )
    material_cycles(wm).emission_sampling = "NONE"
    mu = bpy.data.meshes.new("golden")
    mu.from_pydata([(-70, -70, 0), (70, -70, 0), (70, 70, 0), (-70, 70, 0)], [], [(0, 1, 2, 3)])
    un = obj("GOLDEN", mu, wm, loc=(f0s.x, f0s.y, 0.001))
    un["kind"] = "sea"
    # sky: molten near the sun, umber and plum above, a cold teal behind us that the waves pick up on their near side
    sm, nt, o_ = new_mat("sky27b")
    g = sea.G(nt)
    ds = g.norm(g.position() - (f0s.x, f0s.y, 0.0))
    d = g.dot(ds, xyz(sun_dir))
    up = g.sep(ds)[2]
    warm = g.smooth(d, -0.15, 0.96)
    glow = g.m("POWER", g.smooth(d, 0.30, 0.999), 2.2)
    band = g.exp(up * up * -26.0) * warm
    col = g.mixc(g.mixc(lin("#101E26"), lin("#7A3A1E"), warm), lin("#F0A24A"), g.clamp(glow * 0.85 + band * 0.62))
    _ = nt.links.new(g.emission(col, warm * 0.52 + 0.10 + glow * 1.25 + band * 0.55), o_.inputs["Surface"])
    material_cycles(sm).emission_sampling = "NONE"
    _ = bpy.ops.mesh.primitive_uv_sphere_add(segments=64, ring_count=32, radius=140, location=(f0s.x, f0s.y, 0))
    dome = picked()
    dome.name = "dome27"
    _ = bl.mesh(dome).materials.append(sm)
    for face in bl.mesh(dome).polygons:
        face.use_smooth = True
    c3, bars3, core3 = cursor_sun(
        loc=f0s + sun_dir * 95, h=25, w=2.1, depth=1.0, mat=emit("sun27c", "#FFE9CB", 3.4), core_r=4.5
    )
    pose_sun(bars3, core3, 1.0)
    c3.rotation_mode = "QUATERNION"
    c3.rotation_quaternion = (-sun_dir).to_track_quat("-Y", "Z")

    # the crown: small one round the heel on the beat, the great one when the ball of the foot follows; the beads fly on
    gw = water_fx.m_water("FX_goldwater", milk=0.10)
    put(next(q for q in tree(gw).nodes if q.type == "BSDF_TRANSLUCENT").inputs[0], (1.0, 0.84, 0.58, 1))
    # it may stand until it has fallen: the cut is short
    _ = water_fx.boot_splash(
        name="gold",
        f0=f0s,
        hits=[
            (ball.t, Burst(ball.middle, ball.half, push=2.05, n=27, seed=4, ahead=0.20, flare=1.20)),
            (heel.t, Burst(heel.middle, heel.half, push=1.75, n=19, seed=7, ahead=-0.25, flare=1.1)),
        ],
        f1=2409,
        voxel=0.0009,
        nb=260,
        lamp=40.0,
        mat=gw,
        until=2409,
    )
    lc = bpy.data.collections["gold_lit"]
    for d_, sz_, w_, c_ in (
        (sun_dir * 1.1, 0.30, 150.0, "#FFC67A"),
        (sun_dir * 0.9 + Vector((v_.y, -v_.x, 0)) * 0.8 + Vector((0, 0, 0.25)), 0.25, 70.0, "#FFE3BC"),
    ):
        ls = area(f0s + d_, f0s + Vector((0, 0, 0.05)), sz_, w_, c_)
        ls.light_linking.receiver_collection = lc
        ls.visible_volume_scatter = False
        ls.visible_glossy = False
        only([ls], 2396, 2409)
    bubm = emit("goldspray", "#FFE0AE", 2.6)
    material_cycles(bubm).emission_sampling = "NONE"
    bub = water_fx.burst(
        name="gold_spray",
        f0=heel.t,
        loc=(f0s.x, f0s.y, 0.004),
        r0=0.07,
        up=(0.5, 3.0),
        ou=(0.5, 2.4),
        tau=(0.10, 0.30),
        n=3600,
        rad=(0.0007, 0.0026),
        life=(0.18, 0.60),
        seed=6,
        lead=0.0,
        zmin=0.0,
        mat=bubm,
    )
    bub2 = water_fx.burst(
        name="gold_spray2",
        f0=ball.t,
        loc=(f0s.x + ball.middle[0], f0s.y + ball.middle[1], 0.004),
        r0=0.085,
        up=(0.6, 3.4),
        ou=(0.4, 2.6),
        tau=(0.10, 0.34),
        n=3800,
        rad=(0.0007, 0.0028),
        life=(0.18, 0.60),
        seed=16,
        lead=0.0,
        zmin=0.0,
        mat=bubm,
    )
    for k in (0, 1):
        bl.mesh(bpy.data.objects[f"gold_beads{k}"]).materials[0] = bubm  # drops this small are only light
    only([un, *bars3, core3, dome, bub, bub2], 2398, 2409)
    for f in fr(2398, 2409):
        u = (f - 2398) / 11
        e = 1 - (1 - u) ** 2.2
        go = Vector((0, 0.62 * P7.V0 * (f - 2398), 0))
        p = p0 + v_ * (-0.13 * e) + Vector((0, 0, 0.018 * e)) + go
        # the lens travels with her for more than half of her way: boot, crown and rings stay behind on the left, the
        # hem does not cover the sun
        shoot(
            f=f,
            loc=p,
            q=look(p, f0s + Vector((-0.02, -0.05, 0.205 + 0.03 * e)) + go, 3 - 2.5 * u),
            lens=30,
            fstop=2.0,
            focus=(f0s + Vector((0, 0, 0.08)) - p).length,
        )
    cut_keys(cam, CUT)
    cut_keys(bl.lens(cam), CUT)
    for f, d, key, shade, level, rim, line in (
        (2375, (0.25, -0.5, -0.8), "#FFF1E2", "#B4A3A6", 1.0, 0.8, 1.4),
        (2397, (0.25, -0.5, -0.8), "#FFF1E2", "#B4A3A6", 1.0, 0.8, 1.4),
        (2398, -sun_dir, "#FFEBCB", "#D8C2A4", 1.0, 1.25, 0.42),
        (2409, -sun_dir, "#FFEBCB", "#D8C2A4", 1.0, 1.25, 0.42),
    ):
        gold = f >= 2398
        _ = toon.set_key(
            direction=d,
            key=key,
            shade=shade,
            level=level,
            rim=rim,
            rim_col="#FFC586",
            line=line,
            frame=f,
            ground="#FFC886" if gold else None,
            sky="#D6CFC4" if gold else None,
            amb=1.15 if gold else None,
            trans=1.2 if gold else None,
        )
    cut_keys(bpy.data.objects["TOON_KEY"], CUT)
    never([o for o in bpy.data.collections["HEROINE"].objects if o.type == "MESH"], 2386, 2398)
    _ = world("#0A0706", 0.6)

if __name__ == "__main__":
    S.run(build)
