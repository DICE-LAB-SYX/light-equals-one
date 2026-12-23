from __future__ import annotations

from collections.abc import Callable, Generator, Iterable, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
from typing import Final, NamedTuple, final

from blender.lib.opus_lib import add_node, aim, camera, connect, lin, new_mat
from blender.lib.shot import R, Shot, ease
from blender.shots import (
    S24,
    bigsea,
    empire,
    empire_act,
    empire_answers,
    empire_base,
    empire_city,
    empire_kit,
    empire_life,
    empire_peaks,
    empire_terrace,
    hero_drop,
)
from blender.shots.last_arc import View, arc, arc_phi
from char.lib import toon
from common import bl
from common.bl import lens, mesh, scene
from common.kinds import F64, Bools, Point, Row
from fx import plan25

import bpy
from mathutils import Quaternion, Vector
import numpy as np

S: Final[Shot] = Shot("S25", 2184, 2318, full=True, spp=64, mblur=True, shutter=0.35)
CX: Final[float] = empire_base.CC[0]
CY: Final[float] = empire_base.CC[1]
TZ: Final[float] = empire_city.TER_Z

def terrace_point(x: float, y: float, z: float) -> Vector:
    return Vector((CX + x, CY + y, TZ + z))

def u_(f: float, a: int, b: int) -> float:
    return max(0.0, min(1.0, (f - a) / (b - a)))

# a stroke that lands near the lens: it is thrown a little and comes to rest within six frames
def jolt(f: float, f0: int, tau: float = 2.4) -> float:
    return 0.0 if f < f0 else math.exp(-(f - f0) / tau) * math.cos((f - f0) * 1.9)

@final
@dataclass(slots=True, frozen=True)
class Cut:
    """One set-up. start: its first frame, view: its camera at a frame, from the middle of her terrace, key: the
    direction in which the light travels for her, line: weight of her ink, cursor: how bright the stroke of light
    behind her may be"""

    name: str
    start: int
    view: Callable[[float], View]
    key: Point
    line: float
    cursor: float

CUTS: Final[list[Cut]] = [
    # so low and so far back that the crest of the wave has room above her, the flower and the gate until the end
    Cut(
        name="A",
        start=2184,
        view=lambda f: View(
            loc=(
                -16.3 + 1.7 * ease(u_(f, 2183, 2208)),
                20.6 - 2.6 * ease(u_(f, 2183, 2208)),
                13.6 - 1.2 * ease(u_(f, 2183, 2208)),
            ),
            look=(4.6, -22, 5.4 + 0.8 * ease(u_(f, 2183, 2208))),
            lens=19.4,
            roll=0,
        ),
        key=(0.79, 0.42, -0.44),
        line=1.5,
        cursor=1.6,
    ),
    Cut(
        name="B",
        start=2206,
        view=lambda f: View(
            loc=(-2.75 + 0.12 * u_(f, 2206, 2217), -1.55 + 0.55 * u_(f, 2206, 2217), 1.18),
            look=(0.05, -0.20, 1.40),
            lens=42,
            roll=-1.5,
        ),
        key=(0.60, 0.62, -0.50),
        line=0.7,
        cursor=1.6,
    ),
    Cut(
        name="C",
        start=2217,
        view=lambda f: View(
            loc=(0.55, -2.75 + 0.30 * ease(u_(f, 2216, 2229)), 0.20),
            look=(-0.35, 0.25, 1.95 + 0.55 * ease(u_(f, 2216, 2227))),
            lens=20,
            roll=2,
        ),
        key=(0.70, 0.45, -0.35),
        line=0.8,
        cursor=1.9,
    ),
    Cut(
        name="D",
        start=2229,
        view=lambda f: View(
            loc=(
                -0.42 + 0.22 * u_(f, 2229, 2240),
                -2.12 + 0.24 * ease(u_(f, 2229, 2240)) + 0.05 * jolt(f, 2229),
                1.63 - 0.022 * jolt(f, 2229),
            ),
            look=(-0.03, -0.05, 1.44 - 0.020 * jolt(f, 2229)),
            lens=48,
            roll=1.5 + 0.9 * jolt(f, 2229),
        ),
        key=(0.55, 0.70, -0.45),
        line=0.33,
        cursor=1.0,
    ),
    Cut(
        name="F",
        start=2240,
        view=lambda f: View(
            loc=(212 + 10 * u_(f, 2240, 2251), -792 + 26 * u_(f, 2240, 2251), -310 + 9 * ease(u_(f, 2238, 2252))),
            look=(30, 0, -118),
            lens=25,
            roll=-4,
        ),
        key=(0.79, 0.42, -0.44),
        line=3.0,
        cursor=2.6,
    ),
    Cut(
        name="E",
        start=2251,
        view=lambda f: View(
            loc=(0, -82 + 30 * ease(u_(f, 2245, 2279)), 2.3 + 0.3 * u_(f, 2251, 2274)),
            look=(0, 0, 11.6 - 4.6 * ease(u_(f, 2248, 2276))),
            lens=30,
            roll=0,
        ),
        key=(0.79, 0.42, -0.44),
        line=2.0,
        cursor=2.2,
    ),
    Cut(
        name="G",
        start=2274,
        view=lambda f: View(
            loc=(-2.3 + 0.3 * u_(f, 2274, 2285), 6.0 - 0.6 * ease(u_(f, 2272, 2285)), 0.30),
            look=(0.45, -4.0, 1.75),
            lens=38,
            roll=2,
        ),
        key=(0.80, 0.20, -0.50),
        line=0.75,
        cursor=1.6,
    ),
    Cut(
        name="H",
        start=2285,
        view=lambda f: View(
            loc=(0, -0.6, 43 + 22 * ease(u_(f, 2283, 2298))),
            look=(0, 0, 0),
            lens=16,
            roll=0,
        ),
        key=(0.5, 0.3, -0.8),
        line=2.2,
        cursor=1.5,
    ),
    # just so far back that both hands stay inside the picture
    Cut(
        name="I",
        start=2296,
        view=lambda f: View(
            loc=(0.748 - 0.192 * u_(f, 2296, 2307), -2.056 + 0.12 * ease(u_(f, 2296, 2307)), 1.377),
            look=(-0.02, -0.04, 1.515),
            lens=60,
            roll=1,
        ),
        key=(0.80, 0.62, -0.40),
        line=0.28,
        cursor=1.0,
    ),
    Cut(
        name="J",
        start=2307,
        view=arc,
        key=(0.62, 0.62, -0.46),
        line=0.75,
        cursor=1.0,
    ),
]
END: Final[int] = 2318

def cameras(cuts: Sequence[Cut], end: int) -> None:
    """one camera per set-up, bound to the time line, so that motion blur never smears across a cut"""
    sc = scene()
    for i, cut in enumerate(cuts):
        n, f0, fn = cut.name, cut.start, cut.view
        f1 = (cuts[i + 1].start - 1) if i + 1 < len(cuts) else end
        c = camera(terrace_point(0, -5, 2), look=terrace_point(0, 0, 1), lens=30, clip=200000)
        c.name = "CAM_" + n
        lens(c).clip_start = 0.05
        prev: Quaternion | None = None
        for f in range(f0 - 2, f1 + 3):
            loc, look, le, rl = fn(f)
            c.location = terrace_point(*loc)
            if n == "H":
                c.rotation_mode = "QUATERNION"
                turn = Quaternion((0, 0, 1), math.radians(180 + 4 * u_(f, f0, f1)))
                c.rotation_quaternion = turn @ Quaternion((1, 0, 0), 0.0)
            else:
                _ = aim(c, terrace_point(*look), math.radians(rl))
            if prev and prev.dot(c.rotation_quaternion) < 0:
                c.rotation_quaternion.negate()
            prev = c.rotation_quaternion.copy()
            _ = c.keyframe_insert("location", frame=f)
            _ = c.keyframe_insert("rotation_quaternion", frame=f)
            lens(c).lens = le
            _ = lens(c).keyframe_insert("lens", frame=f)
        if n == "J":
            lens(c).dof.use_dof = True
            lens(c).dof.aperture_fstop = 1.8
            for f in range(f0 - 2, f1 + 3):
                lens(c).dof.focus_distance = hero_drop.focus(
                    f=f, far=(terrace_point(*fn(f).loc) - terrace_point(0, 0, 1.35)).length
                )
                _ = lens(c).dof.keyframe_insert("focus_distance", frame=f)
        m = sc.timeline_markers.new(n, frame=f0)
        m.camera = c
        if f0 <= sc.frame_current <= f1:
            sc.camera = c

@contextmanager
def stepping() -> Generator[None]:
    """new keys of the shading hold until the next one"""
    if (preferences := bpy.context.preferences) is None:
        raise RuntimeError("Blender has no preferences")
    k = preferences.edit
    old = k.keyframe_new_interpolation_type
    k.keyframe_new_interpolation_type = "CONSTANT"
    yield
    k.keyframe_new_interpolation_type = old

def lights(cuts: Sequence[Cut]) -> None:
    c = empire_base.ctl()
    with stepping():
        for q in cuts:
            _ = toon.set_key(
                direction=q.key,
                key="#FFF1DC",
                shade="#BFAECB",
                rim=0.75,
                rim_col="#FFE3B8",
                level=1.0,
                line=q.line,
                frame=q.start,
            )
        for q in cuts:
            c["cursor"] = q.cursor
            _ = c.keyframe_insert('["cursor"]', frame=q.start)
    stepped(bpy.data.objects["TOON_KEY"])
    stepped(c, "cursor")

def stepped(o: bpy.types.Object, path: str = "") -> None:
    """keys that jump at the cut instead of gliding through the set-up before it (the preference above is not obeyed
    by keyframe_insert)"""
    for fc in bl.fcurves(o):
        if path in fc.data_path:
            for q in fc.keyframe_points:
                q.interpolation = "CONSTANT"

def show(objs: Iterable[bpy.types.Object], spans: Sequence[tuple[int, int]]) -> None:
    """render objects only inside [(a,b),...]"""
    for o in objs:
        for f in sorted({q for a, b in spans for q in (a, b + 1)} | {2100}):
            o.hide_render = not any(a <= f <= b for a, b in spans)
            _ = o.keyframe_insert("hide_render", frame=f)

class World(NamedTuple):
    """What the pictures of this shot and of S26 still have to steer."""

    stars: bpy.types.Object
    mountains: list[bpy.types.Object]

def world(shot: Shot, t: Callable[[F64], F64] | None = None) -> World:
    """city, weather and the four answers over the frames of the shot; t: film frame -> world time"""
    _ = empire.empire()
    fr = np.arange(shot.f0 - 1, shot.f1 + 2, dtype=float)
    tw = np.asarray(t(fr) if t else fr, float)

    def hold(f: float) -> float:
        return float(np.interp(f, fr, tw))

    c = empire_base.ctl()
    _ = c.driver_remove('["wt"]')
    for f, x in zip(fr, tw, strict=True):
        c["wt"] = float(x) / 24.0
        _ = c.keyframe_insert('["wt"]', frame=float(f))
    # 1: the crown of the sea: one ring of water round the whole city, 900 metres high. Score: fx/plan25.py ; painter:
    # fx/crown.py (needs shots/S25/cam.json, S26/cam.json: --cam). Here it hangs as a plate behind the city
    _ = bigsea.Plate(R + "/cache/s25/plate/{f:04d}.exr", (CX, CY))
    px = R + "/cache/s25/proxy.npz"
    if os.path.exists(px):
        _ = bigsea.proxies(px, {n: (v.first, v.last) for n, v in plan25.CUTS.items()})
    os.makedirs(R + "/shots/S25", exist_ok=True)
    events = {"sun": [float(q) for q in empire_base.SUN], "haze": [float(q) for q in lin("#9CC3E8")[:3]]}
    _ = Path(R + "/shots/S25/events.json").write_text(json.dumps(events))
    _ = empire_answers.roof_flowers(face=(217, 1420), tilt=14)
    mountains = empire_peaks.peaks(fr, tw)
    stars = empire_answers.day_stars(fr, tw)
    _ = empire_answers.no_spot(empire_answers.petals(fr, tw, keep=free_face))
    _ = empire_answers.pearls(fr, tw, burst=2229)
    _ = S24.crown(tw, fr[0], name=shot.id + "_crown", world=True)
    _ = close_by(shot, fr, tw)
    _ = empire_terrace.silk(shot.id + "_pen", shot.f0, shot.f1, hold=hold)
    _ = S24.ribbons(shot.id + "_ban", shot.f0, shot.f1, hold=hold)
    return World(stars, mountains)

def free_face(path: Callable[[F64 | list[F64]], F64], rad: F64) -> Bools:
    """mask of the small things that never come between the lens and her face on the whole arc 2307-2363 (S25 and S26
    compute the same answer, so nothing pops where they join)"""
    f = np.arange(2307, 2364.0)
    x = path([empire_act.tau(q) for q in f])
    cam = np.array([arc(q).loc for q in f]) + np.array([CX, CY, TZ])
    a = np.array([CX, CY, TZ + 1.52]) - cam
    ls = np.linalg.norm(a, axis=1, keepdims=True)
    a = a / ls
    d = x - cam[:, None]
    s = (d * a[:, None]).sum(-1)
    q = np.linalg.norm(d - s[..., None] * a[:, None], axis=-1)
    near = np.linalg.norm(d, axis=-1).min(0) < 0.45
    return ~(((s > 0.05) & (s < ls) & (q < s / ls * 0.17 + rad[None] * 0.8)).any(0) & (rad > 0.0062)) & ~(
        near & (rad > 0.02)
    )

def close_by(shot: Shot, fr: F64, t: F64) -> list[bpy.types.Object]:
    """what hangs in the air round her when the world stops (last beat of S25, S26): pearls of spray in torn arcs,
    petals, a few birds within reach; and a cloud that lays a quiet blue shade on the floor"""
    r = np.random.default_rng(26)
    o_all: list[bpy.types.Object] = [
        empire_answers.pearls(
            fr=fr,
            t=t,
            name=shot.id + "_mist",
            n=6500,
            box=(4.6, 4.6, 2.3),
            wind=(3.0, 0.9, 0.5),
            size=(0.0026, 0.0050, 0.0095, 0.018),
            p=(0.58, 0.29, 0.11, 0.02),
            seed=26,
            centre=(0, 0, 1.9),
            clear=0.85,
            keep=free_face,
        ),
        empire_answers.petals(
            fr=fr,
            t=t,
            name=shot.id + "_near",
            n=130,
            box=(5.0, 5.0, 2.5),
            wind=(3.4, 1.0, 0.25),
            size=(0.035, 0.075),
            seed=27,
            centre=(0, 0, 1.9),
            clear=1.25,
            keep=free_face,
        ),
    ]
    m = 2600
    k = r.integers(0, 5, m)
    ph = np.array([0.4, 1.7, 2.9, 4.1, 5.4])[k]
    u = r.beta(1.3, 1.6, m)
    ts = (np.asarray(t, float) - 2319)[:, None] * 0.018
    a = ph[None] + u[None] * (1.15 + 0.2 * k[None]) + ts
    rs = (1.7 + 0.42 * k + 0.9 * u * u)[None] + 0.10 * r.normal(size=m)[None] * (1 + 2 * u[None])
    z = (0.35 + 0.30 * k)[None] + (1.9 * u - 1.1 * u**2.4)[None] + 0.07 * r.normal(size=m)[None] * (1 + 2.5 * u[None])
    x = empire_answers.out_of_her_light(np.stack([CX + np.cos(a) * rs, CY + np.sin(a) * rs, TZ + z + 0 * a], -1))
    o_all.append(
        empire_life.drops(
            name=shot.id + "_arcs",
            ps=x,
            rs=r.choice([0.0035, 0.0065, 0.012, 0.023], m, p=[0.50, 0.31, 0.15, 0.04]) * (1 - 0.45 * u),
            f0=fr[0],
            mat=empire_answers.dew_mat(),
        )
    )
    q = 13
    a0 = np.linspace(0, 2 * math.pi, q, endpoint=False) + r.normal(size=q) * 0.2
    rr = r.uniform(3.2, 9.5, q)
    w = (0.055 / np.sqrt(rr / 4))[:, None]
    an = a0[:, None] + w * (np.asarray(t, float)[None] - 2319)
    ps = np.stack(
        [
            CX + np.cos(an) * rr[:, None],
            CY + np.sin(an) * rr[:, None],
            TZ + (2.5 + 0.36 * rr + r.normal(size=q) * 0.5)[:, None] + 0.25 * np.sin(an * 2),
        ],
        -1,
    )
    o_all.append(
        empire_life.birds(
            name=shot.id + "_near_birds",
            ps=ps,
            f0=fr[0],
            span=0.40,
            seed=28,
            orange=0.15,
            rate=(2.2, 3.0),
            glide=0.1,
            wt=t,
        )
    )
    me = bpy.data.meshes.new("FloorShade")
    q_ = [(13.5 * math.cos(b), 13.5 * math.sin(b), 0) for b in np.linspace(0, 2 * math.pi, 48, endpoint=False)]
    me.from_pydata(q_, [], [tuple(range(48))])
    s_ = empire_base.SUN / empire_base.SUN[2] * 26
    o = empire_base.put("FloorShade", me, (CX + s_[0], CY - 3.0 + s_[1], TZ + 26))
    m_, nt, out = new_mat("floor_shade")
    a_ = empire_base.G(nt)
    p_ = nt.nodes.new("ShaderNodeTexCoord").outputs["Object"]
    x_, y_, _ = a_.xyz(p_)
    d = a_.m("SQRT", a_.m("ADD", a_.m("MULTIPLY", x_, x_), a_.m("MULTIPLY", y_, y_)))
    e = a_.ss(a_.m("ADD", d, a_.m("MULTIPLY", a_.m("SUBTRACT", a_.noise(p_, 0.22, 3), 0.5), 6.0)), 7.5, 13.0, 0.10, 1.0)
    tr = add_node(nt, "ShaderNodeBsdfTransparent")
    connect(nt, a_.mix(e, (0, 0, 0), (1, 1, 1)), tr.inputs[0])
    connect(nt, tr.outputs[0], out.inputs["Surface"])
    me.materials.append(m_)
    o.visible_camera = False
    o.visible_diffuse = False
    o.visible_glossy = False
    o.visible_transmission = False
    o_all += before_the_lens(shot, fr, t)
    for q in o_all:
        if q.type == "MESH" and not bl.find(mesh(q).attributes, "_shell"):
            _ = empire_answers.no_spot(q)
    o_all.append(o)
    show(o_all, [(2307, 2363)])
    return o_all

def before_the_lens(shot: Shot, fr: F64, t: F64) -> list[bpy.types.Object]:
    """a few large things on the way of the camera: glass drops the size of a plum, petals, two paper birds. They
    stand still, the arc makes them glide through the picture"""
    r = np.random.default_rng(261)
    ts = (np.asarray(t, float) - 2319)[:, None] * 0.004
    o_all: list[bpy.types.Object] = []

    def spots(phi: Row, d: Row, dx: Row, dz: Row) -> F64:
        """place: d metres in front of the lens when the camera stands at angle phi, dx to the right and dz above its
        axis"""
        x_all: list[F64] = []
        for p_, a, b, c in zip(phi, d, dx, dz, strict=True):
            f = np.interp(p_, [arc_phi(q) for q in range(2300, 2372)], range(2300, 2372))
            at = arc(f)
            l0 = np.array(at.loc)
            v = np.array(at.look) - l0
            v /= np.linalg.norm(v)
            s = np.cross(v, (0, 0, 1))
            s /= np.linalg.norm(s)
            u = np.cross(s, v)
            x_all.append(l0 + v * a + s * b + u * c)
        return np.array(x_all) + np.array([CX, CY, TZ])

    z = spots([arc_phi(hero_drop.F_MID)] * 2, [hero_drop.DIST] * 2, [0.0, 0.1], [0.0, 0.0])
    # the globe of water with the whole world in it
    o_all += hero_drop.make(shot.id + "_globe", tuple(z[0]), tuple((z[1] - z[0]) / 0.1))
    n = 15
    ph = np.linspace(-44, 46, n) + r.normal(size=n) * 1.5
    d = r.choice([0.62, 0.9, 1.35, 2.0], n, p=[0.22, 0.32, 0.28, 0.18])
    sd = np.where(np.arange(n) % 2 == 0, 1, -1)
    low = r.random(n) < 0.66
    cs = spots(
        phi=ph,
        d=d,
        dx=sd * d * r.uniform(0.12, 0.44, n),
        dz=d * np.where(low, r.uniform(-0.29, -0.06, n), r.uniform(0.25, 0.33, n)),
    )
    xs = np.repeat(cs[None], len(fr), 0)
    xs[..., 2] += ts * 0.6
    o_all.append(
        empire_life.drops(
            name=shot.id + "_big",
            ps=xs,
            rs=np.array(
                [
                    0.030,
                    0.018,
                    0.044,
                    0.024,
                    0.052,
                    0.020,
                    0.034,
                    0.026,
                    0.046,
                    0.018,
                    0.040,
                    0.028,
                    0.050,
                    0.022,
                    0.036,
                ]
            )
            * np.clip(d, 0.62, 1.3),
            f0=fr[0],
            mat=empire_answers.pearl_mat(),
        )
    )
    # satellites: every large drop drags two or three small ones
    m = n * 5
    j = np.repeat(np.arange(n), 5)
    y = cs[j] + r.normal(size=(m, 3)) * (0.045 + 0.05 * d[j])[:, None]
    o_all.append(
        empire_life.drops(
            name=shot.id + "_sat",
            ps=np.repeat(y[None], len(fr), 0),
            rs=r.uniform(0.004, 0.013, m),
            f0=fr[0],
            mat=empire_answers.dew_mat(),
        )
    )
    n = 12
    ph = np.linspace(-41, 43, n) + r.normal(size=n) * 2.5
    d = r.uniform(0.7, 2.1, n)
    sd = np.where(np.arange(n) % 2 == 0, -1, 1)
    low = r.random(n) < 0.6
    cs = spots(
        phi=ph,
        d=d,
        dx=sd * d * r.uniform(0.14, 0.46, n),
        dz=d * np.where(low, r.uniform(-0.30, -0.07, n), r.uniform(0.24, 0.33, n)),
    )
    g, fs, uv_ = empire_answers.wind_petal()
    ps = np.zeros((len(fr), n, len(g), 3))
    for i in range(n):
        q = np.linalg.qr(r.normal(size=(3, 3)))[0]
        ax = q[0]
        an: F64 = ts[:, 0] * 2.0
        vs = (g * np.array([1.15, 1, 1]) * r.uniform(0.085, 0.150)) @ q
        for k, an_ in enumerate(an):
            c_, s_ = math.cos(an_), math.sin(an_)
            ps[k, i] = cs[i] + vs * c_ + np.cross(ax, vs) * s_ + ax * (vs @ ax)[:, None] * (1 - c_)
    m = len(g)
    t_ = empire_kit.Tpl(
        verts=ps[0].reshape(-1, 3),
        loops=(fs.ravel()[None] + np.arange(n)[:, None] * m).ravel(),
        counts=np.full(n * len(fs), 4),
        mats=np.full(n * len(fs), empire_kit.PO, np.int16),
        smooth=np.ones(n * len(fs), bool),
        tint=np.repeat(np.where(np.arange(n) % 4 == 3, 0.9, 0.2), m).astype(np.float32),
        rnd=np.repeat((np.arange(n) * 0.618) % 1, m).astype(np.float32),
    )
    o_all.append(
        empire_answers.no_spot(
            empire_life.cached(
                name=shot.id + "_bigpetals",
                t=t_,
                ps=ps.reshape(len(fr), -1, 3),
                f0=fr[0],
                ms=[empire_answers.wind_mat()] * len(empire_kit.MATS),
                uv=np.tile(uv_, (n, 1)),
            )
        )
    )
    cs = spots([-22, 13, 31], [1.75, 1.45, 2.3], [0.62, -0.52, 0.80], [0.55, 0.38, 0.50])
    vel = np.array([(0.8, 0.5, 0.18), (0.9, -0.35, 0.25), (-0.7, 0.6, 0.1)])
    ps = cs[:, None] + vel[:, None] * (ts[None] * 0.5 + (np.asarray(fr, float)[None, :, None] - 2319) * 2e-4)
    o_all.append(
        empire_life.birds(
            name=shot.id + "_bigbirds",
            ps=ps,
            f0=fr[0],
            span=0.30,
            seed=33,
            orange=0.0,
            rate=(0.001, 0.002),
            glide=0.0,
            wt=t,
        )
    )
    return o_all

def build(shot: Shot) -> None:
    # cuts inside the shot: with a centred shutter half of the first frame still belongs to the camera before (the
    # light of the baton, never thinner than a few pixels, swells to a bar)
    shot.scene.render.motion_blur_position = "START"
    _ = empire_act.act(shot)
    h = world(shot)
    lights(CUTS)
    cameras(CUTS, END)
    e = h.stars
    show(e.children, [(2217, 2228), (2251, 2273), (2307, 2318)])
    show(h.mountains, [(2184, 2295), (2307, 2318)])  # not in the close-up: there the sky stays quiet behind her
    for f, az, el, d, fr0 in (
        (2184, 0, 48, 3000, None),
        (2217, -14, 41, 3000, None),
        (2251, 0, 10.5, 3400, (CX, CY - 80, TZ + 2.5)),
        (2307, 0, 13.5, 3600, None),
    ):
        empire_answers.aim_stars(e, az, el, f, from_=fr0, dist=d)
    stepped(e)

if __name__ == "__main__":
    S.run(build)
