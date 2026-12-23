from __future__ import annotations

import contextlib
from dataclasses import replace
import hashlib
from itertools import pairwise
import math
import os
from pathlib import Path
import time
from typing import Final

from blender.lib import baton
from blender.lib.shot import Shot
from blender.shots import act_kit, empire_base, empire_city, last_arc, peel
from char.lib import anim, dyn
from char.lib.acting import FaceTrack, Stroke
from char.lib.dyn import Air
from char.lib.gain import Gain
from common import bl
from common.bl import fill, mesh, scene, skeleton
from common.kinds import F32, F64, Fingers, Floats, Ints, Point, xyz
from common.paths import ROOT
from common.say import say

import bpy
from mathutils import Vector
import numpy as np

R_: Final[str] = ROOT
# first and last frame of the performance, and the frame on which the world stands still
F0: Final[int] = 2150
F1: Final[int] = 2366
STOP: Final[int] = 2319

def tau(f: float | Floats | Ints) -> F64:
    """world time at film frame f: runs, brakes within three frames at the top of the stroke, then almost stands
    still"""
    x = np.asarray(f, float)
    u = np.clip(x - STOP, 0, None)
    return np.where(x <= STOP, x, STOP + 1.25 * (1 - np.exp(-u / 1.25)) + 0.018 * u)

def stamp(rig: bpy.types.Object) -> str:
    h = hashlib.md5(Path(__file__).read_bytes())
    h.update(Path(act_kit.__file__).read_bytes())
    for q in (
        "char/lib/anim.py",
        "char/lib/gait.py",
        "char/lib/dyn.py",
        "char/lib/life.py",
        "char/lib/life.npz",
        "char/lib/dyn_body.npz",
    ):
        h.update(Path(R_ + "/" + q).read_bytes())
    c = R_ + "/char/claude.blend"
    c = c if os.path.exists(c) else R_ + "/char/proxy.blend"
    h.update(f"{os.path.getmtime(c)}{len(skeleton(rig).bones)}".encode())
    return h.hexdigest()[:12]

def play(rig: bpy.types.Object) -> None:
    """She commands, she does not beat time: one hand speaks, the other one is its weight. Every stroke has a breath
    and a sinking before it, five or six frames of fall, a stop that the knees catch, a small rebound, and a hold that
    goes on breathing.
    bar 48  collects herself, eyes shut; draws in (2163), the baton goes up (2172), hangs                      49.1
    strike   49.2 the open hand offers   49.3 the arm sweeps wide behind her, then climbs through 4
    bar 50  the same call, larger; on 4 the tip draws a small circle: the stars turn                             51.1
    out of a deep crouch both arms heave the sea up, she steps after it   51.2 wide open
    51.3  the free hand closes finger by finger round what it has lifted    51.4 the baton climbs, the weight goes
    over one foot, f2319: the hand springs open, everything stands"""
    a = anim.Actor(rig)
    a.place((0, 0), yaw=0)
    a.poise("L", fwd=0.13, wide=0.016)
    b = act_kit.pose
    top = Stroke(at=(0.38, 0.06, 0.86), el=(0.95, -0.30, -0.08), roll=30, flex=-4, dev=-22, ant=0, over=0.012)
    # over the shoulder, as far back as it goes
    hang = Stroke(at=(0.30, -0.08, 0.90), el=(0.94, -0.34, -0.06), roll=22, flex=-15, dev=-34, ant=0, over=0, skew=1.0)
    blow = Stroke(
        at=(0.24, 0.80, -0.40),
        via=[(0.68, 0.30, 0.50), (0.64, 0.70, 0.00)],
        el=(0.66, -0.40, -0.64),
        roll=54,
        flex=0,
        dev=-32,
        over=0.20,
        snap=1.25,
        drift=(0.01, -0.01, 0.04),
    )
    wide = Stroke(
        at=(0.88, -0.12, 0.10),
        via=[(0.36, 0.78, -0.34), (0.74, 0.52, -0.10)],
        el=(0.20, -0.62, -0.76),
        roll=52,
        flex=-4,
        dev=-28,
        over=0.045,
        snap=1.0,
        drift=(0, -0.03, 0.03),
    )
    _ = a.gesture(
        sd="R",
        keys=[
            replace(anim.Call.LOW, f=2140, hand="baton"),
            Stroke(
                f=2163,
                go=2152,
                at=(0.30, 0.30, -0.70),
                el=(0.62, -0.62, -0.48),
                roll=30,
                flex=14,
                dev=-6,
                ant=0,
                over=0,
            ),  # drawn in before her, the elbow stays low: lifted, it looks like a puppet's
            replace(top, f=2171.5, go=2162.4, via=[(0.52, 0.56, -0.34), (0.66, 0.50, 0.30)], skew=1.05),
            replace(hang, f=2178.6, go=2171.5),
            replace(blow, f=2183.5, go=2178.8),
            replace(wide, f=2205.5, go=2198.8),
            replace(top, f=2216.5, go=2208.5, via=[(0.86, 0.06, 0.46)]),
            replace(hang, f=2223.2, go=2216.5, at=(0.24, -0.12, 0.92)),
            replace(
                blow,
                f=2228.3,
                go=2223.5,
                at=(0.56, 0.66, -0.20),
                via=[(0.82, 0.20, 0.46), (0.84, 0.48, 0.06)],
                roll=44,
                over=0.24,
            ),
            replace(wide, f=2251, go=2243.5, at=(0.90, -0.10, 0.20)),
            replace(top, f=2261.5, go=2253, via=[(0.86, 0.06, 0.50)]),
            Stroke(
                f=2270.8,
                go=2262,
                at=(0.54, -0.04, -0.76),
                el=(0.84, -0.54, 0.04),
                roll=-8,
                flex=16,
                dev=-10,
                ant=0,
                over=0.0,
                snap=0.2,
            ),
            Stroke(
                f=2284.4,
                go=2271,
                at=(0.78, 0.06, 0.62),
                via=[(0.78, 0.40, -0.44), (0.80, 0.46, 0.02), (0.72, 0.32, 0.46)],
                el=(0.44, -0.42, -0.79),
                roll=-24,
                flex=-10,
                dev=-20,
                ant=0,
                over=0.03,
                snap=0.0,
                drift=(0, -0.02, 0.02),
            ),
            Stroke(
                f=2297,
                go=2287.5,
                at=(0.55, 0.46, -0.13),
                el=(0.45, -0.35, -0.82),
                roll=-30,
                flex=-12,
                dev=5,
                ant=0,
                over=0.01,
                drift=(0, 0, 0.02),
            ),
            Stroke(
                f=2310.5,
                go=2302.5,
                at=(0.60, 0.36, -0.30),
                el=(0.56, -0.40, -0.73),
                roll=-26,
                flex=-8,
                dev=8,
                ant=0,
                over=0,
            ),  # sinks with the knees, the light still upright
            replace(
                top,
                f=STOP - 0.7,
                go=2310.5,
                at=(0.29, 0.05, 0.945),
                el=(0.90, -0.40, -0.16),
                via=[(0.62, 0.44, 0.16), (0.56, 0.26, 0.62)],
                over=0.02,
                snap=0.9,
            ),
            # she holds the sea. The moment it stands its load comes down on the raised arm: elbow, shoulder and knees
            # give, then she sends it up again on 2330; the same once more behind the globe of water (from 2335 to
            # 2345 it stands before her) and up on 2353; then she draws back for the stroke on 2364
            Stroke(
                f=2325.4,
                go=STOP,
                at=(0.455, 0.205, 0.745),
                el=(0.97, -0.16, -0.18),
                flex=10,
                dev=-12,
                ant=0,
                over=0.03,
                snap=0.1,
                via=(),
            ),
            Stroke(
                f=2330.3,
                go=2325.8,
                at=(0.245, -0.020, 0.985),
                el=(0.90, -0.40, -0.16),
                flex=-13,
                dev=-30,
                ant=0,
                over=0.14,
                snap=1.0,
                via=(),
            ),
            Stroke(
                f=2349.0,
                go=2334.5,
                at=(0.400, 0.165, 0.810),
                el=(0.95, -0.24, -0.20),
                flex=6,
                dev=-14,
                ant=0,
                over=0,
                snap=0.2,
                via=(),
            ),
            Stroke(
                f=2353.6,
                go=2349.2,
                at=(0.250, -0.015, 0.982),
                el=(0.90, -0.40, -0.16),
                flex=-13,
                dev=-30,
                ant=0,
                over=0.14,
                snap=1.0,
                via=(),
            ),
            Stroke(
                f=2366.0,
                go=2357,
                at=(0.250, -0.055, 0.945),
                el=(0.90, -0.42, -0.12),
                flex=-12,
                dev=-31,
                ant=0,
                over=0,
                snap=0.0,
                via=(),
            ),
        ],
        body=0.5,
    )
    held: Fingers = {
        "thumb": (2, 2, 4, 18),
        "index": (14, 16, 10, 3),
        "middle": (18, 20, 12, 0),
        "ring": (20, 22, 12, 1),
        "pinky": (20, 22, 12, 4),
    }
    # the hand that carries what it has lifted: palm up, fingers together; then it closes round it
    shut: Fingers = {
        "thumb": (10, 16, 30, 4),
        "index": (52, 62, 34, 0),
        "middle": (64, 72, 40, 0),
        "ring": (70, 78, 42, 0),
        "pinky": (72, 76, 42, 0),
    }
    _ = a.gesture(
        sd="L",
        keys=[
            replace(anim.Call.REST, f=2140),
            Stroke(
                f=2163,
                go=2153,
                at=(-0.14, 0.44, -0.62),
                el=(0.86, -0.40, -0.32),
                roll=44,
                flex=10,
                hand="court",
                ant=0,
                over=0,
            ),
            Stroke(
                f=2173,
                go=2164.5,
                at=(0.62, 0.16, -0.58),
                el=(0.60, -0.55, -0.58),
                roll=40,
                flex=-12,
                dev=0,
                hand="open",
                ant=0,
                over=0.02,
            ),
            Stroke(
                f=2184.5,
                go=2177.5,
                at=(0.62, -0.36, -0.42),
                el=(0.56, -0.70, -0.44),
                roll=30,
                flex=-14,
                hand="court",
                ant=0,
                over=0.05,
                skew=1.2,
            ),  # thrown back: the weight of the stroke
            Stroke(
                f=2195,
                go=2187,
                at=(0.47, 0.62, -0.20),
                via=[(0.54, 0.20, -0.60), (0.56, 0.60, -0.40)],
                el=(0.50, -0.45, -0.74),
                roll=-72,
                flex=-10,
                hand="open",
                ant=0,
                over=0.03,
            ),
            Stroke(
                f=2215,
                go=2200.5,
                at=(0.46, 0.30, -0.60),
                el=(0.60, -0.55, -0.58),
                roll=-14,
                flex=-4,
                hand="elegant",
                ant=0,
                over=0.02,
            ),
            Stroke(
                f=2229.5,
                go=2222.5,
                at=(0.62, -0.38, -0.30),
                el=(0.50, -0.74, -0.44),
                roll=30,
                flex=-14,
                hand="court",
                ant=0,
                over=0.05,
                skew=1.2,
            ),
            Stroke(
                f=2240,
                go=2230.5,
                at=(0.12, 0.74, -0.20),
                via=[(0.50, 0.16, -0.62), (0.32, 0.56, -0.48)],
                el=(0.70, -0.46, -0.54),
                roll=-82,
                flex=-8,
                hand="open",
                ant=0,
                over=0.03,
            ),
            Stroke(
                f=2262,
                go=2252,
                at=(0.70, 0.30, -0.40),
                el=(0.52, -0.55, -0.65),
                roll=-30,
                flex=-10,
                hand="elegant",
                ant=0,
                over=0.02,
            ),
            Stroke(
                f=2271.2,
                go=2262.6,
                at=(0.52, -0.02, -0.78),
                el=(0.84, -0.54, 0.04),
                roll=-30,
                flex=18,
                hand="cupped",
                ant=0,
                over=0.0,
                snap=0.2,
            ),
            Stroke(
                f=2285,
                go=2271.6,
                at=(0.72, 0.06, 0.66),
                via=[(0.76, 0.42, -0.46), (0.80, 0.48, -0.02), (0.70, 0.34, 0.50)],
                el=(0.44, -0.42, -0.79),
                roll=-66,
                flex=-16,
                hand="open",
                ant=0,
                over=0.03,
                snap=0.0,
                drift=(0, -0.02, 0.02),
            ),
            Stroke(
                f=2295.5,
                go=2287.5,
                at=(0.42, 0.62, -0.25),
                el=(0.56, -0.34, -0.75),
                roll=-128,
                flex=-6,
                dev=0,
                hand=held,
                ant=0,
                over=0.01,
                drift=(-0.02, 0.0, 0.015),
            ),
            Stroke(
                f=2303.8,
                go=2297.6,
                at=(0.34, 0.50, -0.13),
                el=(0.60, -0.38, -0.70),
                roll=-112,
                flex=14,
                hand=shut,
                ant=0,
                over=0,
            ),
            Stroke(f=2310.5, go=2305.5, at=(0.36, 0.42, -0.38), roll=-70, ant=0, over=0),
            Stroke(
                f=STOP - 3.6,
                go=2310.5,
                at=(0.70, 0.12, -0.64),
                el=(0.50, -0.62, -0.60),
                roll=30,
                flex=-26,
                hand="spread",
                over=0.04,
                snap=1.1,
            ),
            Stroke(
                f=2326.2,
                go=2319.6,
                at=(0.57, 0.34, -0.64),
                el=(0.56, -0.60, -0.57),
                roll=18,
                flex=6,
                hand="open",
                ant=0,
                over=0,
                snap=0.2,
            ),
            Stroke(
                f=2331.4,
                go=2326.8,
                at=(0.745, 0.03, -0.555),
                el=(0.48, -0.62, -0.62),
                roll=34,
                flex=-32,
                hand="spread",
                ant=0,
                over=0.13,
                snap=0.9,
            ),  # the open hand gives and answers a few frames later
            Stroke(
                f=2350,
                go=2335,
                at=(0.62, 0.27, -0.65),
                el=(0.54, -0.61, -0.58),
                roll=22,
                flex=0,
                hand="open",
                ant=0,
                over=0,
                snap=0.1,
            ),
            Stroke(
                f=2354.8,
                go=2350.2,
                at=(0.745, 0.03, -0.56),
                el=(0.48, -0.62, -0.62),
                roll=34,
                flex=-32,
                hand="spread",
                ant=0,
                over=0.13,
                snap=0.9,
            ),
            Stroke(f=2366, go=2358, at=(0.71, -0.02, -0.61), roll=28, flex=-22, hand="open", ant=0, over=0, snap=0.0),
        ],
        body=0.3,
        seed=9,
    )
    _ = a.hand("L", shut, 2296.0, 2301.5)  # shut before the cut (2307), little finger first
    _ = a.sway(
        [
            b((10, 0, 3), f=2140, side=0.020, fwd=-0.010, hips=(0, -2, 2), torso=(1, 1, 0)),
            # sinks, gathers to her left
            b((19, 1, 6), f=2163, go=2153, side=0.004, fwd=-0.012, up=-0.045, hips=(4, 0, 8), torso=(7, -1, 8), late=1),
            b(
                head=(-3, 0, 0),
                f=2171,
                go=2161,
                side=-0.026,
                fwd=-0.040,
                up=0.006,
                hips=(-4, 2, -8),
                torso=(-9, 2, -13),
                late=-3,
            ),
            b(
                head=(-6, 1, -2),
                f=2176.3,
                go=2170,
                side=-0.038,
                fwd=-0.066,
                up=0.018,
                hips=(-5, 3, -14),
                torso=(-13, 1, -22),
                late=-1.5,
            ),  # drawn like a bow over the back foot
            b(
                head=(2, -1, 3),
                f=2182.2,
                go=2175.8,
                side=0.022,
                fwd=0.085,
                up=-0.052,
                hips=(6, -2, 8),
                torso=(11, 1, 15),
                late=-1.2,
                over=0.10,
                skew=1.05,
            ),
            b(
                head=(-1, -2, 14),
                f=2196,
                go=2187,
                side=0.030,
                fwd=0.060,
                up=-0.022,
                hips=(2, -3, 2),
                torso=(1, 3, 5),
                late=-3,
            ),
            b(
                head=(-4, 1, -8),
                f=2204.5,
                go=2196.8,
                side=-0.034,
                fwd=-0.020,
                up=-0.006,
                hips=(0, 4, -12),
                torso=(-4, -2, -20),
                late=-1,
                over=0.08,
            ),
            b(
                head=(-20, 0, -6),
                f=2215.5,
                go=2207.5,
                side=-0.020,
                fwd=-0.030,
                up=0.012,
                hips=(-3, 2, -8),
                torso=(-9, 2, -12),
                late=-2,
            ),
            b(
                head=(-16, 1, -4),
                f=2220.6,
                go=2214.6,
                side=-0.038,
                fwd=-0.070,
                up=0.020,
                hips=(-6, 3, -15),
                torso=(-14, 1, -23),
                late=-0.5,
            ),
            b(
                head=(1, -1, 5),
                f=2227.2,
                go=2220,
                side=0.026,
                fwd=0.095,
                up=-0.062,
                hips=(7, -2, 9),
                torso=(12, 1, 16),
                late=-1.2,
                over=0.11,
                skew=1.05,
            ),
            b(
                head=(-1, -2, 16),
                f=2240,
                go=2231.5,
                side=0.034,
                fwd=0.070,
                up=-0.024,
                hips=(2, -4, 4),
                torso=(1, 3, 9),
                late=-3,
            ),
            b(
                head=(-4, 1, -8),
                f=2249.5,
                go=2241.8,
                side=-0.038,
                fwd=-0.020,
                up=-0.006,
                hips=(0, 4, -12),
                torso=(-4, -2, -20),
                late=-1,
                over=0.08,
            ),
            b(
                head=(-18, 0, -6),
                f=2261.5,
                go=2253,
                side=-0.018,
                fwd=-0.030,
                up=0.014,
                hips=(-3, 2, -6),
                torso=(-10, 2, -9),
                late=-2,
            ),
            b(
                head=(13, 0, 0),
                f=2272.2,
                go=2262.3,
                side=-0.010,
                fwd=-0.055,
                up=-0.160,
                hips=(14, 0, 0),
                torso=(25, 0, 0),
                late=-1,
                over=0.0,
            ),
            b(
                head=(-17, 0, 0),
                f=2282.6,
                go=2272.2,
                side=0.010,
                fwd=0.130,
                up=0.022,
                hips=(-6, 0, 0),
                torso=(-17, 0, 2),
                late=1.0,
                over=0.05,
                skew=0.82,
            ),
            b((-13, 0, 0), f=2289, go=2282, side=0.012, fwd=0.140, up=0.010, hips=(-3, 0, 0), torso=(-12, 0, 0)),
            b((9, 1, 0), f=2298, go=2288, side=0.010, fwd=0.0, up=-0.010, hips=(0, 0, 0), torso=(-2, 1, -4), late=-2),
            b(
                head=(0, 0, 4),
                f=2303.5,
                go=2296.5,
                side=0.012,
                fwd=0.0,
                up=-0.016,
                hips=(1, 0, 1),
                torso=(0, 1, -2),
                late=-1,
            ),
            b(
                head=(3, 1, -2),
                f=2310.5,
                go=2303,
                side=0.006,
                fwd=0.010,
                up=-0.070,
                hips=(6, 0, -6),
                torso=(9, 0, -10),
                late=-1,
            ),
            b(
                head=(-11, -3, 8),
                f=STOP - 1.8,
                go=2310,
                side=0.046,
                fwd=0.010,
                up=0.012,
                hips=(-2, -6, 8),
                torso=(-9, 6, 8),
                late=-1.5,
                over=0.04,
            ),
            # we travel round her from her right (-22 degrees, 2319) to her left (+37, 2363): her head goes with us,
            # slower than we do, and her eyes do not let go of the lens. With the head turned the other way she stands
            # like a statue
            # she alone is alive in the standing world: its weight comes down on her at once, side, hip and knees
            # give, the chin comes down with it; she pushes, sinks slowly, pushes, gathers
            b(
                head=(-3, 3, 3),
                f=2325.4,
                go=STOP + 0.6,
                side=0.000,
                fwd=0.024,
                up=-0.055,
                hips=(2, 3, 2),
                torso=(1, -9, 9),
                late=-1.0,
                over=0.03,
                skew=0.80,
            ),
            b(
                head=(-6, -2, -6),
                f=2330.6,
                go=2325.4,
                side=0.058,
                fwd=0.004,
                up=0.018,
                hips=(-3, -8, 9),
                torso=(-9, 9, 7),
                late=-2.0,
                over=0.08,
                skew=0.95,
            ),
            b(
                head=(-3, 2, 4),
                f=2347,
                go=2333.5,
                side=0.012,
                fwd=0.016,
                up=-0.030,
                hips=(1, 0, 5),
                torso=(-3, -2, 7),
                late=1.0,
                over=0.0,
                skew=0.6,
            ),
            b(
                head=(-6, -3, 10),
                f=2354,
                go=2349,
                side=0.054,
                fwd=0.004,
                up=0.017,
                hips=(-2, -7, 7),
                torso=(-9, 8, 7),
                late=-2.0,
                over=0.08,
                skew=0.95,
            ),
            b(
                head=(-5, -1, 24),
                f=2366,
                go=2356.5,
                side=0.032,
                fwd=-0.010,
                up=0.014,
                hips=(-3, -4, 4),
                torso=(-12, 4, 1),
                late=1.0,
                over=0.0,
                skew=0.5,
            ),
        ]
    )
    # the feet: one step into the heave, back again while nobody can see it, then the free foot slides behind on its toe
    st = a.stand
    r0 = Vector((0, 0, 0))
    g, y = st("R", r0, 0, 0.012, 0.30, toe=8.0)
    a.step("R", 2274.6, 2281.4, g, y, h=0.055, touch=-12)
    g, y = st("R", r0, 0, 0.010, -0.05, toe=12.0)
    a.step("R", 2288, 2294.5, g, y, h=0.04, touch=15, flat=5)
    g, y = st("R", r0, 0, -0.030, -0.235, toe=26.0)
    a.step("R", 2307.5, 2314.5, g, y, h=0.035, pitch=46)
    b0 = a.breathing
    # when everything stands still one sees her breathe
    a.breathing = lambda t: b0(t) * (1.0 + 0.8 * anim.ease((t - STOP) / 8.0, "soft"))
    _ = a.bake(F0 - 46, F1 + 2)
    wind = still(
        act_kit.air(
            w=dyn.strong_side((1, 0.36, 0.08), k=0.92),
            ls=[
                (2182, (2, 5, -8), 3.0, 3.5),
                (2207, (-5, 5, 3), 2.0, 5.0),
                (2227, (3, 5, -10), 3.0, 3.5),
                (2252, (-5, 5, 3), 2.0, 5.0),
                (2280, (0, 4, 11), 5.0, 5.0),
                (2317, (2, 3, 9), 5.0, 6.0),
            ],
        )
    )
    _ = dyn.bake(rig, F0, F1, wind=wind, preroll=40, gain=act_kit.CALM)
    heave(rig, wind)
    suspend(rig)

HEAVE: Final[tuple[int, int]] = (2274, 2285)
# between these two cuts of S25 she is seen from behind, rising out of the crouch
FIRM: Final[Gain] = Gain(stiff=12.0, damp=2.0, swing=0.0, wind=0.5)

def heave(rig: bpy.types.Object, wind: Air) -> None:
    """The rise out of the crouch, simulated once more by itself with a firmer petticoat. In the long take her waist
    goes up 18 cm in ten frames: that snatches the wide hem of the crouch inwards while the middle of the skirt is
    still out, and the skirt reads as a balloon.
    Here it stays a bell: drawn straight from the belt, widest at the hem, and the hem follows last. A cut stands
    before and behind, so nothing has to join. Every key of the long take outside stays as it was; on both cuts the
    motion of the picture that ends
    runs on until just before the one that begins (.02 of a frame: Blender merges keys closer than .01), so that no
    motion blur runs across"""
    a, b = HEAVE
    eps = 0.02
    cb = dyn.channelbag(rig)

    def chain(p: str) -> bool:
        return p.startswith('pose.bones["') and p.split('"')[1].rpartition(".")[2].split("~")[0].isdigit()

    def key(c: bpy.types.FCurve) -> tuple[str, int]:
        return (c.data_path, c.array_index)

    old = {key(c): (c.evaluate(a - eps), c.evaluate(b)) for c in cb.fcurves if chain(c.data_path)}
    _ = dyn.bake(rig, a, b, wind=wind, preroll=40, gain={**act_kit.CALM, "skirt": FIRM})
    for c in cb.fcurves:
        if key(c) not in old:
            continue
        kp = c.keyframe_points
        n = len(kp)
        co = np.empty(2 * n, np.float32)
        ip = np.empty(n, np.int32)
        bl.read(kp, "co", co)
        bl.read(kp, "interpolation", ip)
        co = co.reshape(-1, 2)
        i, j = (int(np.searchsorted(co[:, 0], f - 0.01)) for f in (a, b))
        (v, w), e = old[key(c)], c.evaluate(b - eps)
        new = np.concatenate([co[:i], [[a - eps, v]], co[i:j], [[b - eps, e], [b, w]], co[j + 1 :]]).astype(np.float32)
        ip = np.concatenate([ip[:i], [1], ip[i:j], [1], ip[j:]]).astype(np.int32)
        kp.add(2)
        fill(kp, "co", new.ravel())
        fill(kp, "interpolation", ip)
        for h, d in (("handle_left", -3e-4), ("handle_right", 3e-4)):
            q = new.copy()
            q[:, 0] += d
            fill(kp, h, q.ravel())
        c.update()

def still(w: Air) -> Air:
    """the air of the standing world: from STOP on it is the air of one moment. It keeps its push and its shape in
    space, nothing in it moves any more; half of the push goes out of it within a second, so hair and cloth sink a
    little and come to rest while she breathes under them"""

    def f(t: float, xs: F64) -> F64:
        u = t * 24.0 - STOP
        # before the stop exactly the numbers of w: hair in contact magnifies the last digit
        return w(t, xs) if u <= 0 else w(float(tau(t * 24.0)) / 24.0, xs) * (1.0 - 0.34 * (1.0 - math.exp(-u / 14.0)))

    return f

def suspend(rig: bpy.types.Object, live: float = 0.38, swing: float = 14.0) -> None:
    """In the standing world hair and cloth hang in the air as the last stroke threw them: her finest outline stays,
    and they only sway in it. live: how much of the free simulation (which would swing on, sink and bunch up behind
    her) goes through; the rest is the shape of f2319,
    carried by what it hangs on. Hair and cloth bones have no parent, they are keyed in the space of the armature: the
    shape has to be taken along by head, chest, shoulders and hips by hand.
    swing: it follows them as something heavy does: the farther from the root, the later, and a little past (a damped
    swing of so many frames for every metre of length); so one sees the weight when she sinks and when she pushes"""
    sc = scene()
    keep = sc.frame_current
    fr = np.arange(STOP, F1 + 1)
    q = tau(fr)
    k = (live * (1 - np.exp(-(fr - STOP) / 7.0)))[:, None]
    bones = skeleton(rig).bones
    ls = {c.name: c.parent or "hips" for c in dyn.chains(rig)}

    def root(c: str) -> str:
        a = ls[c]
        while a.rpartition(".")[0] in ls and a != "hips":
            a = ls[a.rpartition(".")[0]]
        return a

    anchor = {c: root(c) for c in ls}
    hid = [o for o in sc.objects if o is not rig and o.type in ("MESH", "CURVE", "CURVES") and not o.hide_viewport]
    for o in hid:
        o.hide_viewport = True

    def pose(fs: Floats | Ints) -> dict[str, F64]:
        ms = {a: np.empty((len(fs), 4, 4)) for a in set(anchor.values())}
        for i, f in enumerate(fs.tolist()):
            sc.frame_set(math.floor(f), subframe=float(f - math.floor(f)))
            for a in ms:
                ms[a][i] = np.array(bl.pose(rig).bones[a].matrix)
        return ms

    try:
        now, then = pose(fr), pose(q)
    finally:
        for o in hid:
            o.hide_viewport = False
        sc.frame_set(keep)
    far: dict[str, float] = {}  # how far along its chain a bone sits (m), with what the chain itself hangs on

    def number(n: str) -> list[int]:
        return [int(x) for x in (n.rpartition(".")[2].replace("~", ".") + ".0").split(".")[:2]]

    def reach(b: str) -> float:
        if b not in far:
            c = b.rpartition(".")[0]
            ns = sorted(
                (n for n in bones.keys() if n.rpartition(".")[0] == c and n.rpartition(".")[2].split("~")[0].isdigit()),
                key=number,
            )
            hs = [bones[n].head_local for n in ns]
            before = reach(ls[c]) if ls[c].rpartition(".")[0] in ls else 0.0
            way = before + np.r_[0.0, np.cumsum([(q - p).length for p, q in pairwise(hs)])]
            far.update(zip(ns, way, strict=True))
        return far[b]

    fol: dict[tuple[str, float], tuple[F64, F64, F64]] = {}

    def go(a: str, t: float) -> tuple[F64, F64, F64]:
        """how what hangs on a has moved since the stop: turn, shift, turn as quaternion. t: frames of the swing with
        which it follows"""
        if (a, t) not in fol:
            xs = now[a][:, :3, :4].reshape(len(fr), 12)
            y = xs.copy()
            w = 2 * math.pi / max(t, 1.0)
            x, v = xs[0].copy(), xs[1] - xs[0]
            for i in range(1, len(xs) if t >= 1.0 else 0):
                for j in range(1, 9):
                    v = v + (w * w * (xs[i - 1] + (xs[i] - xs[i - 1]) * j / 8 - x) - 1.2 * w * v) / 8
                    x = x + v / 8
                y[i] = x
            y = y.reshape(-1, 3, 4)
            u, _, vt = np.linalg.svd(y[:, :, :3])
            r_all: F64 = np.einsum("fij,fkj->fik", u @ vt, then[a][:, :3, :3])
            fol[a, t] = (r_all, y[:, :, 3] - np.einsum("fij,fj->fi", r_all, then[a][:, :3, 3]), dyn.matq(r_all))
        return fol[a, t]

    # the curves of every bone of hair and cloth: ("l" or "r": location or rotation, which number of it) -> curve
    cs: dict[str, dict[tuple[str, int], bpy.types.FCurve]] = {}
    for fc in dyn.channelbag(rig).fcurves:
        p = fc.data_path
        if p.startswith('pose.bones["') and p.endswith((".location", ".rotation_quaternion")):
            b = p.split('"')[1]
            c = b.rpartition(".")[0]
            if c in ls and b.rpartition(".")[2].split("~")[0].isdigit():
                cs.setdefault(b, {})[p.rpartition(".")[2][0], fc.array_index] = fc

    def keys(fc: bpy.types.FCurve) -> F32:
        co = np.empty(2 * len(fc.keyframe_points), np.float32)
        bl.read(fc.keyframe_points, "co", co)
        return co.reshape(-1, 2)

    for b, d in cs.items():
        if len(d) < 7:
            continue
        co = {x: keys(fc) for x, fc in d.items()}
        at = {x: np.searchsorted(v[:, 0], fr - 0.01) for x, v in co.items()}
        if any(at[x][-1] >= len(co[x]) for x in co):
            continue

        def v(n: str, m: int, fs: Floats | Ints) -> F64:
            return np.stack([np.interp(fs, co[n, i][:, 0], co[n, i][:, 1]) for i in range(m)], 1)

        m0 = np.array(bones[b].matrix_local)
        r0, h0 = m0[:3, :3], m0[:3, 3]
        q0 = dyn.matq(r0)
        rs, t, qa = go(anchor[b.rpartition(".")[0]], round(2 * swing * reach(b)) / 2)

        def place(x: F64) -> F64:
            return h0 + x @ r0.T

        def turn(x: F64) -> F64:
            return dyn.qmul(q0, dyn.qmul(x, dyn.qinv(q0)))

        pf, pt = place(v("l", 3, fr)), place(v("l", 3, q))
        sf, st = turn(v("r", 4, fr)), turn(v("r", 4, q))
        ps = np.einsum("fij,fj->fi", rs, pt) + t
        ss = dyn.qmul(qa, st)
        sg = np.where((ss * sf).sum(1) < 0, -1.0, 1.0)[:, None]
        pn = ps * (1 - k) + pf * k
        sn = ss * (1 - k) + sg * sf * k
        sn /= np.linalg.norm(sn, axis=1, keepdims=True)
        ln = (pn - h0) @ r0
        qn = dyn.qmul(dyn.qinv(q0), dyn.qmul(sn, q0))
        old = v("r", 4, fr)[0]
        qn *= (
            np.sign((qn[0] * old).sum())
            * np.cumprod(np.r_[1.0, np.where((qn[1:] * qn[:-1]).sum(1) < 0, -1.0, 1.0)])[:, None]
        )
        for (n, i), fc in d.items():
            co[n, i][at[n, i], 1] = (ln if n == "l" else qn)[:, i]
            fill(fc.keyframe_points, "co", co[n, i].ravel())
            fc.update()

# where the cameras stand that see her face from near (local, S24.py and S25.CUTS)
LENS_S24: Final[Point] = (0, -1.95, 1.46)
LENS_D: Final[Point] = (-0.30, -2.0, 1.63)
LENS_I: Final[Point] = (0.65, -2.0, 1.40)

def face_play(rig: bpy.types.Object) -> None:
    """calm, awake, almost nothing: she reads the score of the world. The lids are shut while she collects herself and
    open when we arrive; before a stroke they widen, on the stroke brows and lids go down together, a blink lets it
    go. When all stands still she looks up at what she holds, and as she sends it up on 2330 her eyes come down to
    us"""
    if not any(o.type == "MESH" and any(m and m.name == "face" for m in mesh(o).materials) for o in bpy.data.objects):
        return
    bl.refresh()
    ms = (rig.parent or rig).matrix_world.translation.copy()

    def at(p: Point) -> Point:
        return xyz(ms + Vector(p))

    far = (0, -40, 1.0)

    def arc_lens(f: int) -> Point:
        return at(last_arc.arc(max(2307, min(2364, f))).loc)

    g = act_kit.eyes(
        rig=rig,
        plan=[
            (2150, at((0, -3.0, 0.4))),
            (2163, at(LENS_S24), 3),
            (2184.5, at(far)),
            (2196, at((3.0, -7.0, 1.6))),
            (2205, at((-6.0, -3.0, 1.8))),
            (2211, at((-2.0, -4.0, 5.5))),
            (2222, at((-0.1, -6, 1.6))),
            (2229, at(LENS_D), 1.0),
            (2235.5, at((1.4, -3.0, 1.2)), 2.5),
            (2246, at((-6.0, -3.0, 1.8))),
            (2254, at((-1.0, -4.0, 6.0))),
            (2266, at((0, -3.0, 0.2))),
            (2274, at((0, -9.0, 6.0)), 3),
            (2290, at((0.75, -0.9, 1.42)), 3),
            (2300.5, at(LENS_I)),
            (2307, at((-0.6, -3.0, 4.2)), 3),
            (2326.4, arc_lens, 3),
        ],
        f0=2150,
        f1=2366,
    )
    tr: FaceTrack = {
        "blink": [
            (2150, 1.0),
            (2161.5, 1.0),
            (2164.6, 0.0),
            (2191, 0.0),
            (2193.2, 0.95),
            (2194.2, 0.95),
            (2198.5, 0.0),
            (2243, 0.0),
            (2245.4, 0.96),
            (2246.4, 0.96),
            (2251, 0.0),
            (2262, 0.0),
            (2270, 0.45),
            (2274, 0.35),
            (2278, 0.0),
            (2288, 0.96),
            (2289.5, 0.96),
            (2294, 0.0),
            (2333.6, 0.0),
            (2336.4, 0.97),
            (2337.6, 0.97),
            (2341.2, 0.0),
            (2366, 0.0),
        ],
        **g,
        "mouth": [
            (2150, act_kit.proud(0.45)),
            (2166, act_kit.proud(0.62)),
            (2179, act_kit.proud(0.64)),
            (2183, act_kit.proud(0.58)),
            (2210, act_kit.proud(0.6)),
            (2217, act_kit.proud(0.85)),
            (2228, act_kit.proud(0.85)),
            (2229, act_kit.proud(0.55)),
            (2240, act_kit.proud(0.6)),
            (2296, act_kit.proud(0.64)),
            (2306, act_kit.proud(0.70)),
            (2307, act_kit.proud(0.72)),
            (2327, act_kit.proud(0.74)),
            (2332, act_kit.proud(0.84)),
            (2349, act_kit.proud(0.82)),
            (2354, act_kit.proud(0.92)),
            (2366, act_kit.proud(0.90)),
        ],  # the corners of the mouth level, a trace drawn in; more of it where the lens stands low
        "brow_raise": [
            (2150, 0),
            (2163, 0),
            (2170, 0.08),
            (2178, 0.08),
            (2183, -0.08),
            (2196, 0.03),
            (2217, 0.10),
            (2223, 0.10),
            (2228.5, -0.08),
            (2240, 0.05),
            (2262, 0.10),
            (2272, -0.05),
            (2281, 0.18),
            (2296, 0.0),
            (2304, 0.04),
            (2319, 0.12),
            (2338, 0.0),
            (2343, 0.12),
            (2366, 0.08),
        ],
        "brow_angle": [
            (2150, 0),
            (2166, -0.14),
            (2176, -0.22),
            (2183, -0.46),
            (2192, -0.22),
            (2205, -0.25),
            (2221, -0.18),
            (2228, -0.50),
            (2236, -0.26),
            (2262, -0.12),
            (2272, -0.30),
            (2280, -0.10),
            (2296, -0.18),
            (2305, -0.24),
            (2316, -0.16),
            (2327, -0.28),
            (2332, -0.16),
            (2349, -0.28),
            (2354, -0.18),
            (2366, -0.22),
        ],
        "squint": [
            (2150, 0),
            (2178, 0.0),
            (2183, 0.08),
            (2190, 0.0),
            (2222, 0.0),
            (2228, 0.10),
            (2235, 0.0),
            (2270, 0.10),
            (2279, 0.0),
            (2366, 0.0),
        ],
        "wide": [
            (2150, 0.0),
            (2163, 0.10),
            (2167.5, 0.50),
            (2178, 0.58),
            (2183, 0.36),
            (2192, 0.26),
            (2206, 0.28),
            (2217, 0.34),
            (2223, 0.42),
            (2229, 0.32),
            (2234, 0.38),
            (2240, 0.36),
            (2262, 0.22),
            (2274, 0.10),
            (2281, 0.32),
            (2296, 0.36),
            (2302, 0.42),
            (2309, 0.34),
            (2319, 0.40),
            (2327, 0.32),
            (2331, 0.44),
            (2341, 0.40),
            (2349, 0.36),
            (2353, 0.48),
            (2366, 0.42),
        ],
        "open": [
            (2150, 0),
            (2168, 0),
            (2173, 0.06),
            (2179, 0.04),
            (2184, 0),
            (2217, 0.05),
            (2223, 0.05),
            (2229, 0),
            (2262, 0.0),
            (2271, 0.10),
            (2280, 0.08),
            (2290, 0),
            (2310, 0.04),
            (2318, 0.0),
            (2366, 0),
        ],
        "eye_glow": [
            (2150, 0.0),
            (2163, 0.0),
            (2172, 0.14),
            (2183, 0.22),
            (2196, 0.12),
            (2217, 0.18),
            (2229, 0.22),
            (2242, 0.12),
            (2281, 0.20),
            (2296, 0.15),
            (2319, 0.18),
            (2366, 0.20),
        ],
        "highlight_size": [(2150, 1.3)],
    }
    _ = act_kit.paint("empire", tr, F0, F1)

def act(shot: Shot) -> tuple[bpy.types.Object, bpy.types.Object]:
    """-> her rig and the empty it stands on"""
    rig = shot.cast()
    f = f"{R_}/blender/shots/_cache/act_{stamp(rig)}.blend"
    t = time.time()
    if os.path.exists(f):
        with bl.library(f) as (there, here):
            here.actions = [a for a in there.actions if a.startswith("EMPIRE_ACT")]
        bl.perform(rig, bl.brought(here.actions, bpy.types.Action)[0])
        for b in bl.pose(rig).bones:
            b.rotation_mode = "QUATERNION"
        say("ACT cached", round(time.time() - t, 1), "s")
    else:
        play(rig)
        if rig.animation_data is None or (a := rig.animation_data.action) is None:
            raise RuntimeError(f"{rig.name} has no performance")
        a.name = "EMPIRE_ACT"
        tmp = f"{f}.{os.getpid()}.blend"
        bpy.data.libraries.write(tmp, {a}, fake_user=True)
        with contextlib.suppress(PermissionError):
            os.replace(tmp, f)
        say("ACT baked", round(time.time() - t, 1), "s")
    e = bpy.data.objects.new("STAGE", None)
    scene().collection.objects.link(e)
    e.location = (empire_base.CC[0], empire_base.CC[1], empire_city.TER_Z)
    rig.parent = e
    stick, _, _ = peel.light_baton(rig, "R")
    # before the white curtain of light (S26) its golden rim has to carry it
    _ = baton.keys(stick, "PAPER", [(2150, 0.35), (STOP - 6, 1.3)])
    face_play(rig)
    return rig, e
