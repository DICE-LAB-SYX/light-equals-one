from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
import json
import math
import os
from typing import TYPE_CHECKING, Final, NamedTuple, final

from blender.lib.opus_lib import box, camera
from blender.lib.shot import R, Shot
from blender.shots import act_a as aa
from blender.shots.sea import (
    WARM_DEEP,
    Flare,
    Footfall,
    G,
    Glow,
    Waves,
    X,
    airlight,
    bank,
    both,
    card,
    contacts,
    hair_light,
    heroine,
    lets_light,
    light_mat,
    motes,
    night_mirror,
    onto,
    plus,
    rail,
    sea,
    seg_dist,
    set_interp,
    step_rings,
    toon_lamp,
    toon_uplight,
    train,
    visible,
)
from char.lib import gait, toon
from common.bl import scene
from common.kinds import Point

import bpy
from mathutils import Vector

if TYPE_CHECKING:
    from char.lib.anim import Actor
    from char.lib.dyn import Wind

S: Final[Shot] = Shot("S04", 249, 338, spp=48)
# her hair is lit from the side or from behind: every thread catches the light by itself (hairlook.py)
toon.AIR.silk = 0.6
A0: Final[int] = 249
A1: Final[int] = 338
LENS: Final[float] = 24.0
HOR: Final[float] = 0.205
DH: Final[float] = 8.6
CAMY: Final[float] = -DH
CAMZ: Final[float] = 0.70
K: Final[float] = LENS / 36
STEP: Final[float] = 0.66
VX: Final[float] = STEP / 11.25  # one long step on every beat

def ss(u: float) -> float:
    u = max(0, min(1, u))
    return u * u * (3 - 2 * u)

def vcam(f: float) -> float:
    # her own way and what the lens gains on her: she keeps her place in the picture whatever her speed, the steles
    # and the water fly past
    return VX + 0.1222 * (1 - ss((f - 282) / 44)) + 0.0062 * ss((f - 282) / 44)

def _way() -> dict[int, float]:
    """where the lens is on every whole frame"""
    x = {A0 - 3: -vcam(A0) * 3}
    for f in range(A0 - 2, A1 + 4):
        x[f] = x[f - 1] + vcam(f - 0.5)
    return x

_cx: Final[dict[int, float]] = _way()

def cx(f: float) -> float:
    i = math.floor(f)
    u = f - i
    a = _cx[max(A0 - 3, min(A1 + 3, i))]
    b = _cx[max(A0 - 3, min(A1 + 3, i + 1))]
    return a + (b - a) * u

HX0: Final[float] = cx(A0) + 0.235 * DH / K  # she starts right of the middle; the camera overtakes her

def hx(f: float) -> float:
    return HX0 + VX * (f - A0)

@final
class Release(NamedTuple):
    """One name of the row: the frame on which its light comes on, how far away it stands, where it stands in the
    picture then, and its top (fraction of the frame height above the horizon)."""

    name: str
    date: str
    hit: int
    depth: float
    x: float
    top: float

ST: Final[tuple[Release, ...]] = (
    Release("Opus 4.6", "2026.02.05", 249, 27.0, -0.26, 0.27),  # at f288 all six stand in the frame, in order
    Release("Opus 4.7", "2026.04.16", 257, 13.6, -0.05, 0.30),
    Release("Opus 4.8", "2026.05.28", 266, 6.4, 0.165, 0.36),
    Release("Opus 5", "2026.07.24", 271, 36.0, 0.175, 0.33),
    Release("Opus 5.5", "2026.09.22", 283, 62.0, 0.245, 0.365),
    Release("Opus 5.6", "2026.12.21", 288, 220.0, 0.345, 0.33),
)
FULL: Final[float] = 0.69
HIT7: Final[tuple[int, ...]] = (294, 302, 311, 316, 328, 333)

def grow(f: float) -> float:
    """0..1 height of the sixth: six surges on the riff of bar 7"""
    w = (0.24, 0.17, 0.17, 0.16, 0.15, 0.11)
    return sum(a * (1 - math.exp(-max(0, f - h + 1) / 3.2)) for a, h in zip(w, HIT7, strict=True))

@final
class Stele:
    def __init__(self, i: int) -> None:
        name, date, t0, depth, x_, top = ST[i]
        self.name: str = name
        self.date: str = date
        self.t0: int = t0
        self.depth: float = depth
        self.i: int = i
        k = LENS / 36 * 2.388
        self.x: float = cx(self.t0) + x_ * self.depth / K
        self.y: float = CAMY + self.depth
        self.h0: float = CAMZ + top * self.depth / k
        self.h1: float = CAMZ + FULL * self.depth / k if i == 5 else self.h0
        self.w: float = max(0.085 * self.h0, 0.26) if i < 5 else 0.072 * self.h1

    def h(self, f: float) -> float:
        return self.h0 + (self.h1 - self.h0) * grow(f)

    def on(self, f: float) -> float:
        q = f - self.t0
        if q < -0.5:
            return 0.0
        v = 1 + 2.4 * math.exp(-q / 3.2)
        if self.i == 5:
            v += sum(0.55 * math.exp(-(f - h) / 3.5) for h in HIT7 if f >= h - 0.5)
        return v

    def wide(self, f: float) -> float:
        q = f - self.t0
        return 0.0 if q < -0.5 else 1 + (-0.62 * math.exp(-q / 0.7) + 0.35 * math.exp(-q / 3.0))

def choreo(rig: bpy.types.Object) -> Actor:
    """she walks past them; from the sixth light on she looks up at it"""
    from char.lib import anim

    a = anim.Actor(rig)
    s6 = Stele(5)
    a.place((hx(A0), 0), yaw=90)
    _ = a.walk([(hx(A0), 0), (hx(A0) + STEP * 8, 0)], A0, A0 + 90, run_in=True, stop=False)
    _ = a.look(lambda t: Vector((s6.x, s6.y * 0.35, min(s6.h(t), 80) * 0.35)), 287, 302, w=0.85)
    # GREETS: Opus 4.8 stands between her and the lens; it is lit on f266 and passes on f276

    s3 = Stele(2)
    _ = a.look(lambda t: Vector((s3.x, s3.y, 1.62)), 266.5, 273, until=279.5, out=9, w=0.60)
    _ = aa.arm(
        actor=a,
        sd="R",
        keys=[
            aa.Reach(f=262, at=(0.32, 0.10, -0.90), el=(0.46, -0.72, -0.50), roll=34, flex=-6, hand="court"),
            aa.Reach(f=270, at=(0.46, 0.30, -0.74), el=(0.40, -0.62, -0.66), roll=10, flex=18, hand="elegant"),
            aa.Reach(f=276, at=(0.60, 0.32, -0.56), roll=-14, flex=-6, hand="open"),
            aa.Reach(f=283, at=(0.50, 0.06, -0.78), roll=16, flex=-22),
            aa.Reach(f=292, at=(0.32, 0.04, -0.92), roll=34, flex=-4, hand="court"),
        ],
        space="chest",
        soft=1.6,
        start=262,
        end=268,
        until=290,
        out=14,
        lead=2.4,
    )
    aa.flow(
        actor=a,
        keys=[
            aa.Stance(f=262, torso=(0, 0, 0), face=(0, 0, 0), hips=(0, 0, 0)),
            aa.Stance(f=273, torso=(-1.5, -1, -8), face=(-2, 3, 0), hips=(0, 0, -2)),
            aa.Stance(f=283, torso=(-1, 0.5, 2), face=(-3, 0, 0)),
            aa.Stance(f=294, torso=(-3, 0, 0), face=(-3, 0, 0)),
            aa.Stance(f=345, torso=(-2, 0, 0), face=(-2, 0, 0), hips=(0, 0, 0)),
        ],
        soft=1.6,
    )
    return a

def wind() -> Wind:
    from char.lib import dyn

    return dyn.sea_breeze((-1, 0.25, 0.1), k=1.0)

def build(shot: Shot) -> None:
    _rig, a_all = heroine(
        shot=shot,
        choreo=choreo,
        f0=A0,
        f1=A1,
        wind=wind,
        extra=(DH, LENS, VX, ST, HX0, aa.ver(__file__)),
        gain=gait.CLOTH,
    )
    hair_light(0.8, rim=0.4, glow=0.18)
    ste = [Stele(i) for i in range(6)]
    cam = camera((0, CAMY, CAMZ), lens=LENS)
    _ = rail(cam, lambda f: ((cx(f), CAMY, CAMZ), 0, HOR, LENS), A0, A1)
    fs = contacts(a_all, A0 - 26, A1 + 1)
    s3 = ste[2]
    # PASSING: the light of the near stele goes over her face, breast and hand while she walks by (without it the side
    # that turns to it stays blue)
    toon_lamp(
        point=(s3.x, s3.y + 0.15, 1.55),
        radius=2.7,
        pulse=lambda g: g.curve(
            fn=lambda f: 0.0 if f < s3.t0 - 0.5 else 1.15 + 0.9 * math.exp(-(f - s3.t0) / 4.0), f0=A0 - 1, f1=A1 + 1
        ),
        colour=(1.0, 0.88, 0.72),
        wrap=0.35,
        edge=0.5,
    )
    # steles
    for s in ste:
        lm = light_mat(
            name=f"STELE{s.i}", on=lambda g, s=s: g.curve(s.on, A0 - 1, A1 + 1), cam=1.5, scene=1.8, silk=(1, 6, 0.42)
        )
        b = lets_light(box(f"STELE{s.i}", (1, 1, 1), lm, loc=(s.x, s.y, -1.5), origin="bottom"))
        for f in range(A0 - 1, A1 + 2):
            b.scale = (max(0.001, s.w * s.wide(f)), s.w * 0.2, s.h(f) + 1.5)
            _ = b.keyframe_insert("scale", frame=f)
        set_interp(b)
        visible(b, s.t0)

    def glow_of(s: Stele) -> Glow:
        def fn(g: G, xp: X, zp: X) -> X:
            hs = g.once(f"H{s.i}", lambda: g.curve(s.h, A0 - 1, A1 + 1))
            d = seg_dist(g, xp, zp, s.x, 0, hs, s.w / 2)
            j = g.once(
                k=f"J{s.i}",
                f=lambda: g.curve(
                    lambda f: s.on(f) * (0.42 + 0.58 * math.exp(-max(0, f - s.t0) / 9.0)), A0 - 1, A1 + 1
                ),
            )
            near = s.depth < DH
            return (
                airlight(
                    g=g,
                    d=d,
                    near=0.16 if near else 0.42,
                    wn=s.w * (0.35 if near else 0.5),
                    far=0.0 if near else 0.075,
                    wf=s.h0 * (0.3 if near else 0.42) + (s.h1 - s.h0) * 0.25,
                )
                * j
            )

        return fn

    for s in ste:

        def halo(g: G, x: X, _y: X, z: X, s: Stele = s) -> tuple[Point, X]:
            t = g.frame
            q = 1.0 / s.h1
            n = g.noise(
                p=g.xyz(x * q * 1.5, s.i * 4.1 + t * 0.0011, z * q * 2.4 - t * 0.0018),
                scale=1.0,
                detail=5,
                rough=0.55,
                w=t * 0.004,
                dist=0.5,
            )
            return WARM_DEEP, glow_of(s)(g, x, z) * g.smooth(n, 0.25, 0.78, 0.5, 1.3) * (
                0.5 + 0.7 * g.exp(z * (-5.0 * q))
            ) * g.smooth(g.abs(x - s.x), s.h1 * 2.6, s.h1 * 1.2) * g.smooth(z, s.h1 * 2.4, s.h1 * 1.1) * 0.75

        _ = card(f"HALO{s.i}", halo, (s.x, s.y + s.w * 0.3, s.h1 * 1.2), (s.h1 * 5.4, s.h1 * 2.6))
    for k, (ds, h, d, which) in enumerate(
        (
            (190, 16, 0.7, (5,)),
            (100, 8, 0.5, (5,)),
            (50, 3.4, 0.40, (5, 4)),
            (31, 2.2, 0.32, (5, 3, 4)),
            (20, 1.3, 0.26, (5, 3, 0)),
        )
    ):

        def gl(g: G, _xp: X, _zp: X, which: Sequence[int] = which, ds: float = ds) -> X:
            t: X | None = None
            for i in which:
                if ste[i].depth < ds:
                    continue
                xq, zq = onto(g, ste[i].y)
                t = plus(t, glow_of(ste[i])(g, xq, zq))
            if t is None:
                raise ValueError("a bank of mist without a light behind it")
            return t

        _ = bank(
            name=f"BANK{k}",
            y=CAMY + ds,
            height=h,
            density=d,
            scale=0.9 / h,
            drift=0.8 + k * 0.3,
            glow=gl,
            seed=k + 3.0,
            gain=1.2,
            x0=8,
            width=ds * 2.4 + 30,
        )
    # water: her steps and one great ring at each ignition
    a = step_rings(
        steps=fs,
        scale=1.9,
        slope=0.27,
        pace=3.4,
        flash_r=0.10,
        wave=Flare(*map(float, shot.opt("--wave", "4.4,.50,.36,.13,1.6").split(","))),
    )
    big = step_rings(
        steps=[Footfall(s.t0, s.x, s.y, min(1.4, 0.8 + s.w)) for s in ste[:5]],
        scale=3.2,
        slope=0.17,
        fade=0.45,
        flash=0,
        pace=5.5,
    )
    _ = night_mirror(
        level=2.2,
        az=8.0,
        wide=62.0,
        on=lambda g: g.curve(
            fn=lambda f: 0.30 + 0.70 * sum(1 - math.exp(-max(0, f - s.t0 + 1) / 5.0) for s in ste) / 6,
            f0=A0 - 1,
            f1=A1 + 1,
        ),
    )
    rings = both(
        a,
        big,
        train(
            way=lambda f: hx(f) - 0.16,
            f0=A0,
            f1=A1,
            axis="x",
            length=3.4,
            beat=lambda f: 0.75 + 0.5 * math.exp(-((f - 24) % 11.25) / 3.4),
        ),
    )

    def calm(g: G, _x: X, y: X, _t: X) -> X:
        return g.smooth(g.abs(y), 1.5, 14, 0.06, 1)

    def short(g: G, _x: X, y: X, _t: X) -> X:
        return g.smooth(g.abs(y), 0.5, 7, 0.5, 1)

    _ = sea(
        cam=cam,
        f0=A0,
        f1=A1,
        waves=Waves(seed=9, amp=1.0, slow=0.75),
        hcam=0.72,
        calm=calm,
        calm_short=short,
        half=0.86,
        cols=380,
        rows=560,
        rings=rings,
        tail=False,
    )
    _ = motes(
        name="MOTE",
        cam=cam,
        f0=A0,
        f1=A1,
        n=110,
        near=1.4,
        far=16,
        strength=0.9,
        lens=LENS,
        size=(0.0006, 0.0018),
        drift=(-0.15, 0.05, 0.05),
        towards=False,
    )
    # each ignition throws its light on her from its own side
    toon_uplight(
        pulse=lambda g: g.curve(
            lambda f: sum(math.exp(-(f - q.t) / 5.0) for q in fs if f >= q.t - 0.5), A0 - 1, A1 + 1
        ),
        gain=0.4,
    )
    for s in ste:
        front = s.i in (2, 5)
        # where each light comes from, a little cheated towards the lens
        d = Vector(
            [
                (1, -0.75, -0.30),
                (0.40, -1, -0.25),
                (-0.55, 0.80, -0.25),
                (-0.35, -1, -0.25),
                (-0.75, -1, -0.25),
                (-1, 0.17, -0.36),
            ][s.i]
        ).normalized()
        for q in range(0, 14):
            f = s.t0 + q
            nxt = ste[s.i + 1].t0 if s.i < 5 else 999
            if f >= nxt:
                break
            e = math.exp(-q / 5.0)
            _ = toon.set_key(
                direction=d,
                key="#FFEBD2" if s.i != 5 else "#E9D6BF",
                shade="#3E4A5E" if front else "#2C3546",
                level=(0.78 if front else 1.0) + 0.35 * e,
                rim=(0.35 if front else 2.3) + 0.6 * e,
                rim_col="#FFE9CF",
                line=0.8,
                frame=f,
                trans=0.5,
                amb=1.2,
                occ=1.2,
            )
    set_interp(bpy.data.objects["TOON_KEY"], "CONSTANT")
    write_anchors(cam, ste)

@final
@dataclass(slots=True, frozen=True)
class Mark:
    """Where a stele stands in the picture of frame f."""

    f: int
    top: tuple[float, float]
    base: tuple[float, float]
    width: float
    lit: bool
    inside: bool

@final
@dataclass(slots=True)
class Standing:
    name: str
    date: str
    on: int
    frames: list[Mark] = field(default_factory=list)

@final
@dataclass(slots=True, frozen=True)
class Anchors:
    """What comp/cues.py reads to set the names on the steles."""

    size: tuple[int, int]
    note: str
    steles: list[Standing]

def write_anchors(cam: bpy.types.Object, ste: list[Stele]) -> None:
    from bpy_extras import object_utils

    sc = scene()
    w, h = 2560, 1072
    rows = [Standing(s.name, s.date, s.t0) for s in ste]
    for f in range(A0, A1 + 1):
        sc.frame_set(f)
        for s, row in zip(ste, rows, strict=True):
            t = object_utils.world_to_camera_view(sc, cam, Vector((s.x, s.y, s.h(f))))
            b = object_utils.world_to_camera_view(sc, cam, Vector((s.x, s.y, 0)))
            r = object_utils.world_to_camera_view(sc, cam, Vector((s.x + s.w / 2, s.y, 0)))
            row.frames.append(
                Mark(
                    f=f,
                    top=(round(t.x * w, 1), round((1 - t.y) * h, 1)),
                    base=(round(b.x * w, 1), round((1 - b.y) * h, 1)),
                    width=round(2 * (r.x - b.x) * w, 1),
                    lit=f >= s.t0,
                    inside=bool(0 <= t.x <= 1 and 0 <= t.y <= 1),
                )
            )
    out = Anchors(
        size=(w, h),
        note="pixel positions in the 2560x1072 render, origin top left; add 184 to y for a 2560x1440 frame. top = middle of the upper edge, base = foot on the water, width in px. lit = already burning",
        steles=rows,
    )
    os.makedirs(R + "/shots/S04", exist_ok=True)
    with open(R + "/shots/S04/anchors.json", "w") as file:
        json.dump(asdict(out), file)

if __name__ == "__main__":
    S.run(build)
