from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import math
from math import radians as rad
from typing import Final, Literal, NamedTuple, final

from char.lib import bow, costume_fx, flower, raise_psd, toon
from char.lib.rig import Ctx
from char.modules import skirt, top_paint, top_shape
from char.modules.top_geo import (
    TAU,
    Folds,
    Groove,
    Mesh,
    Points,
    Torso,
    arc_param,
    columns,
    dark,
    dome,
    flip,
    gnorm,
    lengths,
    ngon,
    resample,
    ringlet,
    rolled,
    sheet_faces,
    slab,
    ss,
    sunbutton,
    tube,
    unit,
)
from common.bl import driver, pose, setup, skeleton
from common.kinds import F64, Point
from common.say import say

import bpy
import numpy as np
from scipy.interpolate import CloughTocher2DInterpolator, CubicSpline, PchipInterpolator
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree

# points -> how much every bone holds them
type Weights = dict[str, F64]
type Skin = Callable[[F64], Weights]

J: Final[F64] = np.array([0.128, 0.010, 1.398])
EL: Final[F64] = np.array([0.196, 0.014, 1.130])
WR: Final[F64] = np.array([0.272, -0.006, 0.925])
HA: Final[F64] = np.array([0.302, -0.014, 0.855])  # rig joints, left arm

# ------------------------------------------------------------------ weights
def wbody(ps: F64) -> Weights:
    """hips / spine / chest / clavicle / half-arm weights of every torso layer: a function of the rest position only"""
    x, _y, z = columns(ps.reshape(-1, 3))
    ax = np.abs(x)
    h = ss(1.12, 1.22, z)
    c = ss(1.17, 1.30, z)
    ch = h * c
    sh = ss(0.040, 0.112, ax) * ss(1.300, 1.385, z)
    r = np.hypot(ax - J[0], z - J[2])
    hf = np.where(ax < J[0], 1 - ss(0.012, 0.066, r), 1.0)
    ws = {"hips": 1 - h, "spine": h * (1 - c), "chest": ch * (1 - sh)}
    for s, m in (("L", x > 0), ("R", x <= 0)):
        ws["shoulder." + s] = ch * sh * (1 - hf) * m
        ws["x_arm." + s] = ch * sh * hf * m
    return ws

def wlow(ps: F64, z0: float = 1.158, z1: float = 1.140) -> Weights:
    """what lies on the top of the skirt (peplum, its piping, the chains round the waist): the hips above, below them
    the very ribs that carry the cloth under it, so that it rides on the skirt when a thigh lifts it.
    With the hips alone its points sink up to 5 cm into the skirt as soon as she steps far, rises or kneels"""
    p = ps.reshape(-1, 3)
    ws = wbody(p)
    k = ss(z0, z1, p[:, 2])
    i = np.nonzero(k > 0.002)[0]
    if not len(i):
        return ws
    a, f, b = skirt.prof(p[i, 2])
    c = (f + b) / 2
    r = (b - f) / 2
    ph = np.arctan2(p[i, 0] / a, -(p[i, 1] - c) / r)
    for _ in range(5):
        s, q = np.sin(ph), np.cos(ph)
        n = unit(np.stack([r * s, -a * q], 1))
        e = ((p[i, :2] - np.stack([a * s, c - r * q], 1)) * n).sum(1)
        x = p[i, :2] - n * e[:, None]
        ph = np.arctan2(x[:, 0] / a, -(x[:, 1] - c) / r)
    ws = {b_: w * (1 - k) for b_, w in ws.items()}
    for b_, j, w in skirt.rib_list(skirt.rib_weights(ph, p[i, 2])):
        v = np.zeros(len(p))
        v[i[j]] = w * k[i[j]]
        ws[b_] = v
    return ws

def wneck(ps: F64) -> Weights:
    p = ps.reshape(-1, 3)
    n = ss(1.446, 1.476, p[:, 2] - 0.17 * (p[:, 1] - 0.019))
    return {"chest": 1 - n, "neck": n}

class Follow(NamedTuple):
    """How far a chain of the cape follows the elbow: hanging or lifted sideways, more per radian that the arm swings
    back, more per radian that it swings forward; and the share when the arm is up (all of it from 10 degrees over the
    horizon)."""

    rest: float
    back: float
    fwd: float
    up: float

# from the front edge round the arm to the back. The ribs over the arm go with it, the front edge follows a gesture to
# the front, the back edge a gesture to the back. Otherwise the sleeve comes out between two ribs. The shares of the
# raised arm are a smooth fan from the front edge over the shoulder to the back edge, so that no chain pushes its
# neighbour. The shape of the cloth itself comes from the keys of raise_psd
FOLLOW: Final[tuple[Follow, ...]] = (
    Follow(0.50, -0.20, 0.30, 0.26),
    Follow(1.0, -0.10, 0.0, 0.78),
    Follow(1.0, 0.0, 0.0, 1.0),
    Follow(1.0, 0.0, 0.0, 1.0),
    Follow(0.70, 0.50, -0.15, 0.90),
    Follow(0.30, 0.90, -0.10, 0.55),
)

def swing_vars(rig: bpy.types.Object, d: bpy.types.Driver, bone: str) -> None:
    """p, q: the swing of a bone about its own x and z (radians), whatever its twist"""
    channels: tuple[tuple[str, Literal["ROT_X", "ROT_Z"]], ...] = (("p", "ROT_X"), ("q", "ROT_Z"))
    for n, ch in channels:
        v = d.variables.new()
        v.name = n
        v.type = "TRANSFORMS"
        g = v.targets[0]
        g.id = rig
        g.bone_target = bone
        g.transform_type = ch
        g.transform_space = "LOCAL_SPACE"
        g.rotation_mode = "SWING_TWIST_Y"

def height_var(rig: bpy.types.Object, d: bpy.types.Driver, s: str) -> None:
    """h: how high the elbow is, seen from the chest"""
    v = d.variables.new()
    v.name = "h"
    v.type = "TRANSFORMS"
    g = v.targets[0]
    g.id = rig
    g.bone_target = "x_el." + s
    g.transform_type = "LOC_Y"
    g.transform_space = "LOCAL_SPACE"

def swing_drive(rig: bpy.types.Object, c: bpy.types.Constraint, s: str, f: Follow) -> None:
    """influence of a constraint = rest + back * (radians the arm has swung back) + fwd * (forward), 0..1, and `up`
    when the elbow is high"""
    bone = "upperarm." + s
    u = skeleton(rig).bones[bone].matrix_local.to_3x3()
    d = driver(c, "influence")
    swing_vars(rig, d, bone)
    height_var(rig, d, s)
    b = f"({u[0][0]:.4f}*p+{u[0][2]:.4f}*q)"
    r = "smoothstep(.19,.33,h)"
    d.expression = f"min(1,max(0,{f.rest}+{f.back}*max({b},0)+{f.fwd}*max(-{b},0)))*(1-{r})+{f.up}*{r}"
    assert len(d.expression) < 256

CALM: Final[float] = 0.92  # how much of their own swing the chains of the cape lose over a raised arm
# they point this far below the elbow (metres): cloth on a raised arm lies down on the sleeve instead of standing off
# it like a cuff
SAG: Final[float] = 0.11

def helpers(ctx: Ctx, roots: Sequence[F64]) -> None:
    """roots: for every chain of the left cape that follows the arm its point on the seam"""
    for s, m in (("L", 1), ("R", -1)):

        def f(p: F64) -> Point:
            return (m * p[0], p[1], p[2])

        _ = ctx.bone("x_arm." + s, "shoulder." + s, f(J), f(EL))
        _ = ctx.bone("x_elb." + s, "upperarm." + s, f(EL), f(WR))
        for k, p in enumerate(roots):
            # carried by whatever carries the seam at that place
            _share, holder = max((float(w[0]), b) for b, w in wbody(p).items() if not b.endswith(".R"))
            _ = ctx.bone(
                name=f"x_cape{k}.{s}",
                parent=holder.replace(".L", "." + s),
                head=f(p),
                tail=f(EL - np.array([0, 0, SAG])),
            )
        _ = ctx.bone("x_sag." + s, None, f(EL), f(EL - np.array([0, 0, SAG])))
        _ = ctx.bone("x_el." + s, "chest", f(EL), f(EL + np.array([0, 0, 0.05])))
        _ = ctx.bone("x_sh." + s, "chest", f(J), f(J + np.array([0, 0, 0.05])))
    ctx.after.append(constrain)

def constrain(rig: bpy.types.Object) -> None:
    """what the helper bones do when the rig stands"""
    bones = pose(rig).bones
    for s in "LR":
        for b, t in (("x_arm.", "upperarm."), ("x_elb.", "forearm.")):
            c = setup(bones[b + s].constraints.new("COPY_ROTATION"), target=rig, subtarget=t + s)
            c.owner_space = "LOCAL"
            c.target_space = "LOCAL"
            c.influence = 0.5
        for b, to in (("x_sag.", "forearm."), ("x_el.", "forearm."), ("x_sh.", "upperarm.")):
            # x_el, x_sh: where elbow and shoulder joint are, seen from the chest (local y up, z forward): they drive
            # the shoulder shapes
            _ = setup(bones[b + s].constraints.new("COPY_LOCATION"), target=rig, subtarget=to + s, head_tail=0.0)
        for k, follow in enumerate(FOLLOW):
            c = setup(
                node=bones[f"x_cape{k}.{s}"].constraints.new("DAMPED_TRACK"),
                target=rig,
                subtarget="x_sag." + s,
                head_tail=1.0,
                track_axis="TRACK_Y",
            )
            c.influence = follow.rest
            swing_drive(rig, c, s, follow)
    # a cape that is pushed up lies tight round the shoulder: the higher the elbow, the nearer its chains stay to the
    # shape they are given (x_rib: a copy of every chain, carried by its helper bone without any swing)
    for b in bones:
        if not b.name.startswith("capelet#"):
            continue
        n = int(b.name[8:10])
        s = "L" if n < NC else "R"
        k = n if n < NC else 2 * NC - 1 - n
        c = setup(b.constraints.new("COPY_TRANSFORMS"), target=rig, subtarget=f"x_rib{k}{int(b.name[11:13])}.{s}")
        c.owner_space = "POSE"
        c.target_space = "POSE"
        c.influence = 0.0
        d = driver(c, "influence")
        height_var(rig, d, s)
        d.expression = f"{CALM}*smoothstep(.17,.32,h)"
    raise_psd.apply(rig)  # shapes of a raised arm: shoulder, sleeve cap, cape

# ------------------------------------------------------------------ materials
@dataclass(slots=True, frozen=True)
class Cloths:
    """the materials of the upper body"""

    ivory: bpy.types.Material
    ivory_in: bpy.types.Material
    black: bpy.types.Material
    black_in: bpy.types.Material
    gold: bpy.types.Material
    pipe: bpy.types.Material
    bind: bpy.types.Material
    orange: bpy.types.Material
    cord: bpy.types.Material
    frill: bpy.types.Material
    flute: bpy.types.Material
    peplum: bpy.types.Material

def materials() -> Cloths:
    return Cloths(
        ivory=toon.toon("top_ivory", "ivory", threshold=0.21, tones=toon.CLOTH),
        ivory_in=toon.toon("top_ivory_in", "#D9C4BF", "#A88C87", tones=toon.CLOTH),
        black=toon.toon("top_black", "black", spec=0.45, spec_col="#4A464D", spec_size=0.88),
        black_in=toon.toon("top_black_in", "#1E1716", "#120D0C"),
        gold=toon.gold("top_gold"),
        pipe=toon.gold("top_goldcord", wrap=(0.0017, 0.17, 1)),
        bind=toon.toon("top_corset_bind", "#2C2628", "#151112", spec=0.30, spec_col="#4A464D", spec_size=0.90),
        orange=toon.toon("top_orange", "orange"),
        cord=top_paint.cord(),
        frill=top_paint.frill(),
        flute=top_paint.flute(),
        peplum=top_paint.peplum(),
    )

SEAM: Final[str] = "#6E4A44"
WL: Final[str] = "#4A2A25"  # colour of seams and of the contour of white cloth
# ------------------------------------------------------------------ corset outline (shared by blouse and corset)
_ZT: Final[PchipInterpolator] = PchipInterpolator(
    x=np.radians([-1, 0, 20, 45, 70, 90, 135, 181]), y=[1.2405, 1.2405, 1.2397, 1.2325, 1.2275, 1.2262, 1.2252, 1.2250]
)
_ZB: Final[PchipInterpolator] = PchipInterpolator(
    x=np.radians([-1, 0, 45, 90, 181]), y=[1.1635, 1.1635, 1.1655, 1.1690, 1.1680]
)

def ztop(th: float | F64) -> F64:
    a = np.abs(np.asarray(th, float))
    return _ZT(a) + 0.0035 * np.exp(-((a / rad(2.6)) ** 2))

def zbot(th: F64) -> F64:
    return _ZB(np.abs(th))

_CZ: Final[tuple[float, ...]] = (1.155, 1.160, 1.170, 1.185, 1.200, 1.215, 1.228, 1.242, 1.250)
# half width, front and back line against the height
_CA: Final[PchipInterpolator] = PchipInterpolator(
    x=_CZ, y=[0.0770, 0.0757, 0.0742, 0.0727, 0.0738, 0.0760, 0.0787, 0.0800, 0.0800]
)
_CF: Final[PchipInterpolator] = PchipInterpolator(
    x=_CZ, y=[-0.0985, -0.0985, -0.0983, -0.0982, -0.0982, -0.0984, -0.0986, -0.0986, -0.0986]
)
_CB: Final[PchipInterpolator] = PchipInterpolator(
    x=_CZ, y=[0.0420, 0.0415, 0.0405, 0.0395, 0.0405, 0.0425, 0.0450, 0.0470, 0.0475]
)

def corset_point(th: float | F64, z: float | F64, o: float | F64 = 0.0) -> F64:
    th, z = np.broadcast_arrays(np.asarray(th, float), np.asarray(z, float))
    a, f, b = _CA(z), _CF(z), _CB(z)
    c = (f + b) / 2
    d = (b - f) / 2
    s, k = np.sin(th), np.cos(th)
    r = (np.abs(s) ** 2.15 + np.abs(k) ** 2.15) ** (-1 / 2.15)
    return np.stack([(a + o) * s * r, c - (d + o) * k * r, z], -1)

# ------------------------------------------------------------------ parts
def blouse(ctx: Ctx, b: Torso, u_: Under) -> None:
    nu = 176
    i9, i11 = float(b.t[9]), float(b.t[11])
    tt = np.concatenate(
        [
            np.linspace(0.14, 0.50, 9)[:-1],
            np.linspace(0.50, i9, 14)[:-1],
            np.linspace(i9, i11 + 0.035, 23),
        ]
    )
    th = np.linspace(0, TAU, nu, endpoint=False)
    ths, tts = np.meshgrid(th, tt)
    a = (ths + math.pi) % TAU - math.pi
    ps = b.point(ths, tts)
    n = b.normal(ths, tts)
    h = ps[..., 2] - ztop(a)
    c = np.cos(ths)
    amp = np.where(c > 0, 0.0045 + (0.0128 - 0.0045) * np.abs(c) ** 1.3, 0.0045 + 0.0045 * np.abs(c))
    bag = ss(-0.005, 0.011, h) * (1 - 0.85 * ss(0.014, 0.062, h))
    u = a * 0.088
    rng = np.random.default_rng(5)
    it: list[Groove] = []
    x = -0.275
    while x < 0.270:
        w = rng.uniform(0.0040, 0.0068)
        ls = rng.uniform(0.022, 0.050)
        it.append(
            Groove(
                u=x + rng.normal(0, 0.0012),
                w=w,
                d=rng.uniform(0.0030, 0.0050),
                v1=-0.004,
                v0=ls,
                sl=rng.uniform(-0.10, 0.10),
            )
        )
        x += rng.uniform(0.0125, 0.0210)
    f = Folds(it, TAU * 0.088)
    g = f.disp(u, h) * ss(-0.012, 0.004, h)
    ps = ps + n * (bag * amp + g)[..., None]
    ps[..., 2] -= 0.0045 * bag * amp / 0.0128
    mir = np.array([-1.0, 1, 1])
    ps = np.where(
        ps[..., :1] > 0, u_.draw_in(ps, room_behind), u_.draw_in(ps * mir, room_behind) * mir
    )  # under both halves
    v = ps.reshape(-1, 3)
    fc, ic = sheet_faces(len(tt), nu, True, True)
    uv = np.stack(np.meshgrid(np.arange(nu + 1) / nu + 0.5, 1 - (tt - tt[:1]) / (tt[-1:] - tt[:1])), -1)
    _ = (
        Mesh()
        .add(v, fc, wbody(v), uv[ic[..., 0], ic[..., 1]].reshape(-1, 2))
        .out(ctx=ctx, name="top_blouse", mats=top_paint.blouse(b, f, tt, ztop), outline=0.0030, line=WL)
    )

def yoke_line(b: Torso) -> tuple[PchipInterpolator, F64]:
    """edge of the yoke on the torso surface: angle -> t"""
    fs = [
        (0, 1.405),
        (0.030, 1.394),
        (0.060, 1.376),
        (0.085, 1.3655),
        (0.0985, 1.3695),
        (0.1040, 1.3795),
        (0.1098, 1.3910),
        (0.1155, 1.4055),
    ]
    ks = [
        (0.1155, 1.4050),
        (0.1095, 1.3880),
        (0.1000, 1.3690),
        (0.0850, 1.3560),
        (0.0600, 1.3470),
        (0.0300, 1.3415),
        (0, 1.3395),
    ]
    q = (
        [b.find(*p) for p in fs]
        + [(math.pi / 2, b.t[4] + 0.12 * (b.t[5] - b.t[4]))]
        + [b.find(*p, back=True) for p in ks]
    )
    a = np.array([abs(x[0]) for x in q])
    a[-1] = math.pi
    t = np.array([x[1] for x in q])
    return PchipInterpolator(a, t), a

def way_to(line: F64, ps: F64) -> F64:
    """distance of every point of ps to the nearest of a dense line"""
    d, _i = cKDTree(line).query(ps)
    return d

def yoke(ctx: Ctx, b: Torso, m: Cloths) -> None:
    tf, a = yoke_line(b)
    al = np.linspace(0, math.pi, 1500)
    h = b.off(al, tf(al), 0.005)
    ls = lengths(h)
    n = 82
    ac = np.interp(np.linspace(0, float(ls[-1]), n + 1), ls, al)
    for k in (4, 8):
        ac[np.abs(ac - a[k]).argmin()] = a[k]  # corner and shoulder point exactly on a column
    th = np.concatenate([-ac[::-1], ac[1:-1]])
    r = np.array([*np.linspace(0, 0.84, 8), 0.92, 0.965, 1.0])
    ths, r_ = np.meshgrid(th, r)
    tt = 0.010 + (tf(np.abs(ths)) - 0.010) * r_
    o = 0.0046 + 0.0006 * ss(0.6, 1, r_)
    p = b.off(ths, tt, o)
    hem = np.concatenate([h[::-1] * np.array([-1, 1, 1]), h])
    d = way_to(hem, p)
    d = d - d[-1:]
    uv = np.stack([ths / TAU + 0.5, 1 - r_], -1)
    uv = np.concatenate([uv, uv[:, :1] + np.array([1, 0])], 1)
    uu = th / TAU + 0.5
    # one column beyond the back seam on both sides
    th2 = np.concatenate([th[-1:] - TAU, th, th[:1] + TAU])
    uu2 = np.concatenate([uu[-1:] - 1, uu, uu[:1] + 1])
    d2 = np.concatenate([d[:, -1:], d, d[:, :1]], 1)
    al_ = np.interp(np.abs(th2), al, ls) * np.sign(th2)
    s = slab(p, 0.0022, -1, True, uv)
    _ = (
        Mesh()
        .add(s.v, s.f, wbody(s.v), s.u, s.lining)
        .out(
            ctx=ctx,
            name="top_yoke",
            mats=[top_paint.yoke(uu2, r, d2, al_, float(a[4])), m.ivory_in],
            outline=0.0017,
            line=SEAM,
            sharp=50,
        )
    )

@final
class Chest:
    """points over the front of the torso addressed by (x,z)"""

    def __init__(self, b: Torso) -> None:
        self.f: CloughTocher2DInterpolator = b.front_y()

    def point(self, x: F64, z: F64, o: float | F64 = 0.0) -> tuple[F64, F64]:
        x, z = np.broadcast_arrays(np.asarray(x, float), np.asarray(z, float))
        e = 0.003
        y = self.f(x, z)
        n = unit(
            np.stack(
                [
                    (self.f(x + e, z) - self.f(x - e, z)) / (2 * e),
                    -np.ones_like(y),
                    (self.f(x, z + e) - self.f(x, z - e)) / (2 * e),
                ],
                -1,
            )
        )
        return np.stack([x, y, z], -1) + n * np.asarray(o, float)[..., None], n

HEM: Final[Points] = [
    (-0.0985, 1.3712),
    (-0.079, 1.3600),
    (-0.0437, 1.3295),
    (-0.020, 1.3125),
    (0, 1.3020),
    (0.020, 1.3125),
    (0.0437, 1.3295),
    (0.079, 1.3600),
    (0.0985, 1.3712),
]

def bib(ctx: Ctx, cs: Chest, m: Cloths) -> None:
    h = resample(np.array([(x, 0, z) for x, z in HEM]), 77)
    c = np.linspace(-1, 1, 77)
    r = np.array([*np.linspace(0, 0.9, 9), 0.95, 1.0])
    cc, r_ = np.meshgrid(c, r)
    tx = cc * 0.0115
    tz = 1.4270 - 0.0045 * np.abs(cc)
    hx, hz = h[:, 0][None], h[:, 2][None]
    x = tx + (hx - tx) * r_
    z = tz + (hz - tz) * r_
    fold = np.zeros_like(cc)
    for a, w, d in (
        (-0.80, 0.05, 0.0022),
        (-0.55, 0.055, 0.0030),
        (-0.30, 0.05, 0.0030),
        (-0.10, 0.04, 0.0030),
        (0.14, 0.045, 0.0030),
        (0.36, 0.05, 0.0032),
        (0.60, 0.055, 0.0030),
        (0.84, 0.05, 0.0020),
    ):
        fold = fold - d * np.exp(-((np.abs(cc - a) / w) ** 1.6)) * np.sin(math.pi * np.clip(r_ * 1.02, 0, 1)) ** 0.6 * (
            1 - 0.75 * r_
        )
    p, _n = cs.point(x, z, 0.0104 + 0.0030 * np.sin(math.pi * r_) * (1 - np.abs(cc)) + fold)
    s = slab(p, 0.0022, -1, uv=np.stack([cc * 0.5 + 0.5, 1 - r_], -1))
    d = way_to(resample(p[-1], 2000), p)
    cloth = top_paint.bib(c * 0.5 + 0.5, r, d, lengths(p[-1]), np.arange(2, 75))
    _ = (
        Mesh()
        .add(s.v, s.f, wbody(s.v), s.u, s.lining)
        .out(
            ctx=ctx,
            name="top_bib",
            mats=[cloth, m.ivory_in],
            outline=0.0016,
            line=SEAM,
            sharp=50,
        )
    )

def ruffle(
    arr: F64,
    ds: F64,
    ns: F64,
    l_all: F64,
    lam: float,
    seed: int,
    amp: float,
    over: float,
    drop: float,
    flare: float,
    lean: float,
    nv: int,
    spw: int,
    pinch: float = 0.22,
    p: float = 0.75,
    jit: float = 0.32,
    vary: float = 0.35,
    lvar: float = 0.10,
    lj: float = 0.0,
) -> tuple[F64, F64]:
    """Gathered strip that hangs from the closed polyline arr: ds down vectors, ns outward vectors, l_all length, lam
    mean wave length. amp depth of the folds / over sideways overhang at the hem / lean one gentle and one steep wall
    (sign = side) / drop crests hang lower / pinch folds at the seam.
    Returns the (nv,nu,3) grid and the phase per column (crests at integers)."""
    ls = lengths(arr)
    tot = float(ls[-1])
    rng = np.random.default_rng(seed)
    k = max(2, round(tot / lam))
    w = 1 + jit * rng.uniform(-1, 1, k)
    w = np.concatenate([np.zeros(1), np.cumsum(w)]) / w.sum() * tot
    am = 1 + vary * rng.uniform(-1, 1, k + 1)
    ll = 1 + lvar * rng.uniform(-1, 1, k + 1)
    lr = lj * rng.uniform(-1, 1, k + 1)
    for x in (am, ll, lr):
        x[-1] = x[0]
    ph = np.linspace(0, k, k * spw + 1)[:-1]
    s = np.interp(ph, np.arange(k + 1), w) if k < 3 else PchipInterpolator(np.arange(k + 1), w)(ph)
    av = PchipInterpolator(np.arange(k + 1), am)(ph)
    lv = PchipInterpolator(np.arange(k + 1), ll)(ph)

    def f3(xs: F64) -> F64:
        return np.stack([np.interp(s, ls, x) for x in columns(xs)], -1)

    a, d, o, ln = f3(arr), unit(f3(ds)), unit(f3(ns)), np.interp(s, ls, l_all) * lv
    t = unit(np.roll(a, -1, 0) - np.roll(a, 1, 0))
    le = np.interp(s, ls, np.full(len(arr), lean)) + (PchipInterpolator(np.arange(k + 1), lr)(ph) if lj else 0.0)
    q = TAU * ph
    x = q + le * (np.cos(q) - 1)
    c, s2 = np.cos(x), np.sin(2 * q) * (1 - 0.85 * np.clip(le * 2, -1, 1) * np.sin(q))
    v = np.linspace(0, 1, nv)[:, None]
    g = pinch + (1 - pinch) * v**p
    lm = np.gradient(s) * spw
    ps: F64 = (
        a[None]
        + d[None] * (ln * v * (1 + drop * (c * av - 0.3) * v))[..., None]
        + o[None] * (flare * ln * v + amp * lm * g * c * av)[..., None]
        + t[None] * (over * lm * v**1.2 * s2 * av)[..., None]
    )
    return ps, ph

def meander(om: float, tau: F64) -> tuple[F64, F64]:
    """one fold of a hanging ruffle seen from above: x (0..1, may run back) and y (0 valley, 1 crest, 0 valley); om =
    steepest angle in degrees, above 90 the fold lies over its neighbour"""
    t = np.linspace(0, 1, 241)
    a = rad(om) * np.sin(TAU * t)

    def f(b: F64) -> F64:
        return np.concatenate([np.zeros(1), np.cumsum(0.5 * (b[1:] + b[:-1]))])

    x = f(np.cos(a))
    y = f(np.sin(a))
    return np.interp(tau, t, x / x[-1:]), np.interp(tau, t, (y - y.min()) / (y.max() - y.min()))

def cascade(
    arr: F64,
    ds: F64,
    ns: F64,
    l_all: F64,
    lam: float,
    seed: int,
    om: tuple[int, int] = (98, 117),
    om0: int = 50,
    depth: float = 0.0080,
    drop: float = 0.30,
    nv: int = 11,
    spw: int = 26,
    jit: float = 0.34,
    vary: float = 0.30,
    lvar: float = 0.12,
    skew: float = 0.16,
    base: float = 0.0008,
) -> tuple[F64, F64]:
    """Gathered strip as it is drawn on the sheet: every fold lies a little over the next one, its crest hangs lower,
    the valley stays in front of the cloth below. The hem is one S-curve that runs through the whole strip.
    Same arguments as ruffle(); depth = height of a crest above the valley in metres. One crest sits in the middle.
    Returns the (nv,nu,3) grid and the phase per column (crests at integers)"""
    ls = lengths(arr)
    tot = float(ls[-1])
    r = np.random.default_rng(seed)
    k = max(3, round(tot / lam))
    k += 1 - k % 2
    h = k // 2
    w = 1 + jit * r.uniform(-1, 1, k)
    w[h] = 1.15
    for q in (slice(0, h), slice(h + 1, k)):
        w[q] *= (k / 2 - w[h] / 2) / w[q].sum()
    b = np.concatenate([np.zeros(1), np.cumsum(w)]) / w.sum() * tot
    oh = om[0] + (om[1] - om[0]) * r.permutation((np.arange(k) + 0.5) / k)
    dp = depth * (1 + vary * r.uniform(-1, 1, k))
    ll = 1 + lvar * r.uniform(-1, 1, k)
    sk = skew * r.uniform(-1, 1, k)
    i = np.append(np.repeat(np.arange(k), spw), k - 1)
    tau = np.append(np.tile(np.arange(spw) / spw, k), 1.0)

    def bl(a: F64) -> F64:
        return np.interp(i + tau - 0.5, np.arange(k), a)

    dp, ll = bl(dp), bl(ll)
    d_, o_ = unit(ds), unit(ns)
    ps: list[F64] = []

    def f3(xs: F64, s: F64) -> F64:
        return np.stack([np.interp(s, ls, x) for x in columns(xs)], -1)

    for q in np.linspace(0, 1, nv):
        xs = np.zeros(len(tau))
        ys = np.zeros(len(tau))
        for j in range(k):
            c = i == j
            xs[c], ys[c] = meander(om0 + (oh[j] - om0) * q**0.80, tau[c])
        s = b[i] + (b[i + 1] - b[i]) * (xs + sk[i] * (ys - 0.5) * q * (ys > 0))
        ps.append(
            f3(arr, s)
            + unit(f3(d_, s)) * (np.interp(s, ls, l_all) * ll * q * (1 + drop * (ys - 0.45) * q))[:, None]
            + unit(f3(o_, s)) * (base + dp * (0.20 + 0.80 * q**1.1) * ys)[:, None]
        )
    return np.stack(ps), i + tau + 0.5

def frill(
    ctx: Ctx,
    name: str,
    mats: list[bpy.types.Material],
    w: Skin,
    ps: F64,
    out: int,
    ph: F64,
    th: float = 0.0011,
    outline: float = 0.0018,
    closed: bool = False,
    mirror: bool = False,
    line: str = "line",
) -> bpy.types.Object:
    """cloth strip from a ruffle grid, ph the phase per column; uv = (wave phase/4, 1-v) for the tiling ruffle
    texture; mats: outer cloth and lining"""
    grid, vv = rolled(ps, out, closed)
    u = np.concatenate([ph, ph[-1:] + ph[1:2]]) if closed else ph
    s = slab(grid, th, out, closed, uv=np.stack(np.meshgrid(u / 4, 1 - vv), -1))
    return (
        Mesh()
        .add(s.v, s.f, w(s.v), s.u, s.lining, mirror=mirror)
        .out(ctx, name, mats, outline=outline, sharp=62, line=line)
    )

def jabot(ctx: Ctx, c: Chest, m: Cloths) -> None:
    h = resample(np.array([(x, 0, z) for x, z in HEM]), 240)
    x, z = h[:, 0], h[:, 2]
    p, n = c.point(x, z + 0.0034, 0.0048)
    t_ = unit(np.gradient(p, axis=0))
    per = unit(np.cross(t_, n))
    per *= np.sign(-per[:, 2:3])
    d = unit(per * 0.55 + np.array([0, 0, -1.0]) * 0.65 + n * 0.10)
    ls = np.interp(np.abs(x), [0, 0.03, 0.08, 0.0985], [0.0245, 0.0235, 0.0205, 0.0150])
    r, ph = cascade(p, d, n, ls, 0.0225, 12, depth=0.0068, drop=0.34, nv=11, spw=24)
    _ = frill(ctx, "top_jab1", [m.flute, m.ivory_in], wbody, r, -1, ph, outline=0.0015, line=SEAM)
    _ = ctx.chain(
        name="jabot",
        parent="chest",
        pts=[(0, -0.098, 1.312), (0, -0.112, 1.290), (0, -0.116, 1.268), (0, -0.114, 1.246)],
        stiff=0.55,
        damp=0.12,
        grav=0.6,
        wind=0.5,
        radius=0.006,
        collide=False,
    )

    def wj(vs: F64) -> Weights:
        z = vs[:, 2]
        f = ss(1.300, 1.262, z) * 0.75
        ws = {k: w * (1 - f) for k, w in wbody(vs).items()}
        for b, i, w in ctx.chain_w("jabot", np.clip((1.312 - z) / 0.066, 0, 1)):
            ws[b] = np.zeros(len(vs))
            ws[b][i] = w * f[i]
        return ws

    for k, (pts, o, l0, l1, lam, sd, am) in enumerate(
        [
            (
                [(-0.0475, 1.3240), (-0.026, 1.3105), (0, 1.3005), (0.026, 1.3105), (0.0475, 1.3240)],
                0.0105,
                0.0300,
                0.0235,
                0.0245,
                24,
                0.0085,
            ),
            (
                [(-0.0350, 1.3060), (-0.019, 1.2950), (0, 1.2870), (0.019, 1.2950), (0.0350, 1.3060)],
                0.0050,
                0.0400,
                0.0290,
                0.0250,
                33,
                0.0090,
            ),
        ]
    ):
        h = resample(np.array([(x, 0, z) for x, z in pts]), 160)
        x, z = h[:, 0], h[:, 2]
        p, n = c.point(x, z, o)
        t_ = unit(np.gradient(p, axis=0))
        per = unit(np.cross(t_, n))
        per *= np.sign(-per[:, 2:3])
        ax = np.abs(x) / abs(pts[0][0])
        d = unit(per * 0.22 + np.array([0, 0, -1.0]) + n * 0.30 + np.stack([np.sign(x) * ax * 0.30, 0 * x, 0 * x], -1))
        ls = l0 + (l1 - l0) * ax
        r, ph = cascade(p, d, n, ls, lam, sd, depth=am, drop=0.36, nv=13, spw=26)
        _ = frill(ctx, f"top_jab{k + 2}", [m.flute, m.ivory_in], wj, r, -1, ph, outline=0.0016, line=SEAM)

def armhole_frill(ctx: Ctx, b: Torso, tf: PchipInterpolator, ms: Cloths) -> None:
    x = Mesh()
    th = np.linspace(rad(55), rad(84), 60)
    a = b.off(th, tf(th) - 0.012, 0.0036)
    n = b.normal(th, tf(th))
    d = unit(b.point(th, tf(th) + 0.01) - b.point(th, tf(th) - 0.01))
    ls = np.interp(np.linspace(0, 1, 60), [0, 0.15, 0.6, 1], [0.0125, 0.0135, 0.0110, 0.0050])
    for m, sd in ((False, 61), (True, 62)):
        r, ph = cascade(
            arr=a,
            ds=d + n * 0.30,
            ns=n - d * 0.30,
            l_all=ls * 1.12,
            lam=0.0150,
            seed=sd,
            om=(88, 106),
            depth=0.0042,
            drop=0.30,
            nv=8,
            spw=18,
        )
        r, vv = rolled(r, -1, b=0.0003)
        s = slab(r, 0.0010, -1, uv=np.stack(np.meshgrid(ph / 4, 1 - vv), -1))
        _ = x.add(s.v, s.f, wbody(s.v), s.u, s.lining, mirror=m)
    _ = x.out(ctx, "top_armfrill", [ms.flute, ms.ivory_in], outline=0.0011, sharp=62, line=SEAM)

def corset(ctx: Ctx, m: Cloths) -> None:
    nu = 168
    th = np.linspace(0, TAU, nu, endpoint=False)
    a_all = (th + math.pi) % TAU - math.pi
    v = np.array([0, 0.035, *np.linspace(0.10, 0.90, 6), 0.965, 1.0])
    zt, zb = ztop(a_all), zbot(a_all)
    zs = zt[None] + (zb - zt)[None] * v[:, None]
    ths = np.broadcast_to(th, zs.shape)
    bone = (24, 46, 68, 92, 118)
    dg = np.degrees(np.abs(a_all))[None]
    ribs = np.zeros_like(dg)
    for b in bone:
        ribs = ribs + np.exp(-(((dg - b) / 2.3) ** 2))
    p = corset_point(ths, zs, 0.0011 * ribs)
    s = slab(p, 0.0030, -1, True, np.stack(np.meshgrid(np.arange(nu + 1) / nu, v), -1))
    r = 0.080
    h = 0.074
    _ = (
        Mesh()
        .add(s.v, s.f, wbody(s.v), np.stack([s.u[:, 0] + 0.5, 1 - s.u[:, 1]], 1), s.lining)
        .out(ctx=ctx, name="top_corset", mats=[top_paint.corset(r, h, bone), m.black_in], outline=0.0032, sharp=50)
    )
    e = Mesh()
    for z, d in ((zt, -1), (zb, 1)):
        o = corset_point(th, z + d * 0.0016, 0.0007)
        n = unit(corset_point(th, z + d * 0.0016, 0.01) - corset_point(th, z + d * 0.0016, 0.0))
        q = tube(
            ps=o,
            sec=ngon(8),
            rx=0.0025,
            ry=0.0017,
            closed=True,
            frame=(unit(np.cross(np.roll(o, -1, 0) - np.roll(o, 1, 0), n)), n),
        )
        _ = e.add(q[0], q[1], wbody(q[0]), q[2])
    _ = e.out(ctx, "top_corset_bind", m.bind, outline=0.0016)

def collar(ctx: Ctx, m: Cloths) -> None:
    nu = 100
    th = np.linspace(0, TAU, nu, endpoint=False)
    c, s_ = np.cos(th), np.sin(th)
    w = np.abs(c) ** 2

    def ring(a: float, yf: float, yb: float, zf: float, zs: float, zb: float) -> F64:
        y0 = (yf + yb) / 2
        d = (yb - yf) / 2
        return np.stack([a * s_, y0 - d * c, np.where(c > 0, zs + (zf - zs) * w, zs + (zb - zs) * w)], -1)

    ks = np.array(
        [
            (0, 0.0445, -0.0225, 0.0590, 1.4360, 1.4490, 1.4490),
            (0.25, 0.0400, -0.0205, 0.0555, 1.4430, 1.4550, 1.4560),
            (0.6, 0.0372, -0.0200, 0.0528, 1.4520, 1.4640, 1.4660),
            (1.0, 0.0368, -0.0205, 0.0520, 1.4610, 1.4725, 1.4750),
        ]
    )
    cs = CubicSpline(ks[:, 0], ks[:, 1:])
    rows = np.linspace(0, 1, 6)
    rng = np.random.default_rng(2)
    ps = np.stack([ring(*cs(v)) for v in rows])
    it = [
        Groove(u=x, w=rng.uniform(0.0016, 0.0026), d=0.0010 * rng.uniform(0.7, 1.2), v0=0.0, v1=1.0)
        for x in np.arange(0, TAU * 0.045, 0.0085) + rng.normal(0, 0.0012, int(np.ceil(TAU * 0.045 / 0.0085)))
    ]
    ps += gnorm(ps, True) * Folds(it, TAU * 0.045).disp((th * 0.045)[None], rows[:, None])[..., None]
    s = slab(ps, 0.0016, 1, True, np.stack(np.meshgrid(np.arange(nu + 1) / nu, rows), -1))
    _ = (
        Mesh()
        .add(s.v, s.f, wneck(s.v), s.u, s.lining)
        .out(ctx=ctx, name="top_collar", mats=[top_paint.band(), m.ivory_in], outline=0.0020, line=WL, sharp=50)
    )
    a_all = ring(*cs(0.985))
    a_all = np.concatenate([a_all, a_all[:1]])
    way = np.append(th, TAU)
    n = np.stack([np.sin(way), -np.cos(way), 0 * way], -1)
    up = np.broadcast_to(np.array([0, 0.05, 1.0]), n.shape)
    ls = 0.0145 + 0.0012 * np.cos(way * 3)
    fr_ = np.exp(-(((way + math.pi) % TAU - math.pi) ** 2) / rad(13) ** 2)
    ls = ls - 0.0050 * fr_
    r, ph = ruffle(
        arr=a_all,
        ds=up,
        ns=n,
        l_all=ls,
        lam=0.0205,
        seed=8,
        amp=0.27,
        over=0.09,
        drop=0.10,
        flare=0.34,
        nv=9,
        spw=18,
        pinch=0.16,
        p=1.1,
        lean=0.2,
        vary=0.42,
        jit=0.38,
        lvar=0.12,
        lj=0.35,
    )
    _ = frill(
        ctx=ctx,
        name="top_collar_frill",
        mats=[m.frill, m.ivory_in],
        w=wneck,
        ps=r,
        out=1,
        ph=ph,
        closed=True,
        outline=0.0014,
        line=SEAM,
    )

# ------------------------------------------------------------------ sleeves
# left arm; the right one is mirrored with other folds
AX: Final[F64] = unit(EL - J)
FX: Final[F64] = unit(WR - EL)

def warm(ps: F64) -> Weights:
    """clavicle / half arm / upper arm / half elbow / forearm / hand weights for sleeve parts of the left arm"""
    p = ps.reshape(-1, 3)
    s = (p - J) @ AX
    e = (p - EL) @ FX
    h = (p - WR) @ unit(HA - WR)
    a = ss(-0.004, 0.050, s)
    b = ss(-0.052, -0.010, e)
    c = ss(-0.010, 0.018, e)
    d = 0.55 * ss(-0.004, 0.040, h)
    return {
        "x_arm.L": 1 - a,
        "upperarm.L": a * (1 - b),
        "x_elb.L": a * b * (1 - c),
        "forearm.L": a * b * c * (1 - d),
        "hand.L": a * b * c * d,
    }

US: Final[F64] = np.array(
    [
        (0.1220, 0.0290, 1.4100, 0.0060, 0.0140),
        (0.1235, 0.0292, 1.4045, 0.0185, 0.0300),
        (0.1262, 0.0294, 1.3925, 0.0280, 0.0415),
        (0.1300, 0.0296, 1.3730, 0.0350, 0.0465),
        (0.1368, 0.0295, 1.3420, 0.0385, 0.0470),
        (0.1455, 0.0290, 1.3050, 0.0402, 0.0455),
        (0.1552, 0.0285, 1.2680, 0.0418, 0.0458),
        (0.1655, 0.0278, 1.2310, 0.0452, 0.0490),
        (0.1752, 0.0266, 1.1960, 0.0515, 0.0565),
        (0.1830, 0.0252, 1.1660, 0.0572, 0.0635),
        (0.1885, 0.0238, 1.1440, 0.0595, 0.0662),
        (0.1935, 0.0216, 1.1260, 0.0575, 0.0632),
        (0.1972, 0.0194, 1.1150, 0.0500, 0.0540),
        (0.1996, 0.0178, 1.1090, 0.0395, 0.0420),
        (0.2010, 0.0170, 1.1062, 0.0315, 0.0330),
    ]
)

@final
class Tube:
    """sleeve surface around a curved centre line: phi 0 = front, 90 deg = outside of the arm, 180 = back"""

    def __init__(self, ks: F64) -> None:
        self.knots: F64 = np.asarray(ks, float)
        d = np.r_[
            0,
            np.cumsum(
                np.linalg.norm(np.diff(self.knots[:, :3], axis=0), axis=1) + 0.25 * np.abs(np.diff(self.knots[:, 3]))
            ),
        ]
        self.length: float = d[-1]
        self.u: F64 = d / d[-1]
        self.sp: PchipInterpolator = PchipInterpolator(self.u, self.knots)
        self.cs: CubicSpline = CubicSpline(self.u, self.knots[:, :3])

    def point(self, ph: float | F64, t: float | F64, o: float | F64 = 0.0) -> F64:
        ph, t = np.broadcast_arrays(np.asarray(ph, float), np.asarray(t, float))
        q = self.sp(t)
        c = self.cs(t)
        a = unit(self.cs(t, 1))
        y = np.array([0, 1.0, 0])
        e2 = unit(y - a * (a @ y)[..., None])
        e1 = np.cross(a, e2)
        return c + e1 * ((q[..., 3] + o) * np.sin(ph))[..., None] - e2 * ((q[..., 4] + o) * np.cos(ph))[..., None]

UP: Final[Tube] = Tube(US)

def puff_folds(seed: int) -> Folds:
    """a few deep loops above the band, small gathers between them, long soft folds from the shoulder; u = angle*.055
    m, v = 0..1 down the sleeve"""
    rng = np.random.default_rng(seed)
    it: list[Groove] = []
    per = TAU * 0.055
    n = 6
    o = rng.uniform(0, 1)
    for k in range(n):
        it.append(
            Groove(
                u=(k + o + rng.uniform(-0.22, 0.22)) * per / n,
                w=rng.uniform(0.0062, 0.0092),
                d=rng.uniform(0.0080, 0.0125),
                v1=0.985,
                v0=rng.uniform(0.785, 0.850),
                sl=rng.uniform(-0.06, 0.06),
                cr=0.42,
                big=1,
            )
        )
    for k in range(n):
        it.append(
            Groove(
                u=(k + o + 0.5 + rng.uniform(-0.15, 0.15)) * per / n,
                w=rng.uniform(0.0030, 0.0042),
                d=rng.uniform(0.0030, 0.0048),
                v1=0.985,
                v0=rng.uniform(0.88, 0.92),
                sl=rng.uniform(-0.05, 0.05),
                cr=0.4,
                big=0,
            )
        )
    n = 7
    o = rng.uniform(0, 1)
    for k in range(n):
        it.append(
            Groove(
                u=(k + o + rng.uniform(-0.25, 0.25)) * per / n,
                w=rng.uniform(0.0070, 0.0110),
                d=rng.uniform(0.0028, 0.0050),
                v1=0.06,
                v0=rng.uniform(0.36, 0.62),
                sl=rng.uniform(-0.03, 0.03),
                cr=0.45,
                big=2,
            )
        )
    return Folds(it, per)

def sleeve(ctx: Ctx, m: Cloths, side: str, u_: Under) -> None:
    mir = side == "R"
    sd = 40 + 7 * mir
    nu = 112
    ph = np.linspace(0, TAU, nu, endpoint=False)
    x = Mesh()
    t = np.concatenate([np.linspace(0, 0.60, 14)[:-1], np.linspace(0.60, 0.78, 8)[:-1], np.linspace(0.78, 1, 19)])
    phs, tt = np.meshgrid(ph, t)
    p = UP.point(phs, tt)
    n = -gnorm(p, True)
    fs = puff_folds(sd)
    g = Folds([f for f in fs.it if f.big], fs.p).disp(phs * 0.055, tt) * np.clip(UP.sp(tt)[..., 3] / 0.045, 0.45, 1.1)
    g = g + 0.0022 * np.sin(2 * phs + 5.2 * tt + sd) * np.sin(math.pi * tt)
    p = p + n * g[..., None]
    p = u_.draw_in(p, room)
    v = p.reshape(-1, 3)
    fc, ic = sheet_faces(len(t), nu, True, True)
    uv = np.stack(np.meshgrid(np.arange(nu + 1) / nu, 1 - t), -1)
    us = uv[ic[..., 0], ic[..., 1]].reshape(-1, 2)
    cap = list(range(nu))
    us = np.concatenate([us, np.zeros((nu, 2))])
    _ = x.add(v, [*fc.tolist(), cap], warm(v), us, mirror=mir)
    _ = x.out(ctx, "top_puff" + side, top_paint.puff(fs, sd, side, UP.length), outline=0.0032, line=WL)
    # fitted lower sleeve
    ks = np.array(
        [
            (0.2008, 0.0170, 1.1080, 0.0312, 0.0322),
            (0.2050, 0.0158, 1.0980, 0.0305, 0.0312),
            (0.2190, 0.0110, 1.0650, 0.0288, 0.0292),
            (0.2330, 0.0060, 1.0320, 0.0285, 0.0286),
            (0.2480, 0.0000, 0.9965, 0.0300, 0.0300),
            (0.2580, -0.0042, 0.9730, 0.0322, 0.0322),
            (0.2622, -0.0060, 0.9632, 0.0335, 0.0335),
        ]
    )
    lo = Tube(ks)
    nu = 64
    ph = np.linspace(0, TAU, nu, endpoint=False)
    t = np.linspace(0, 1, 18)
    phs, tt = np.meshgrid(ph, t)
    rng = np.random.default_rng(sd + 1)
    it: list[Groove] = []
    for _k in range(5):
        it.append(
            Groove(
                u=rng.uniform(0, TAU * 0.03),
                w=0.0040,
                d=rng.uniform(0.0012, 0.0022),
                v0=rng.uniform(0.30, 0.45),
                v1=0.0,
                sl=rng.uniform(-0.08, 0.08),
            )
        )
    for _k in range(6):
        it.append(
            Groove(
                u=rng.uniform(0, TAU * 0.03),
                w=0.0036,
                d=rng.uniform(0.0014, 0.0026),
                v0=rng.uniform(0.55, 0.75),
                v1=1.0,
                sl=rng.uniform(-0.06, 0.06),
            )
        )
    fl = Folds(it, TAU * 0.03)
    rows = np.array([0.075, 0.175, 0.275, 0.375, 0.475])
    hw = np.interp(rows, [0.05, 0.5], [0.0185, 0.0120])
    p = lo.point(phs, tt)
    p = p - gnorm(p, True) * fl.disp(phs * 0.03, tt)[..., None]
    s = slab(p, 0.0020, -1, True, np.stack(np.meshgrid(np.arange(nu + 1) / nu, 1 - t), -1))
    _ = (
        Mesh()
        .add(s.v, s.f, warm(s.v), s.u, s.lining, mirror=mir)
        .out(
            ctx=ctx,
            name="top_lower" + side,
            mats=[top_paint.lower(fl, hw, lo.length, LACE, sd, side), m.ivory_in],
            outline=0.0028,
            line=WL,
            sharp=50,
        )
    )
    # gather band below the elbow with its standing frill
    t = np.linspace(-0.02, 0.115, 7)
    phs, tt = np.meshgrid(ph, t)
    p = lo.point(phs, np.clip(tt, 0, 1), 0.0036 + 0.0008 * np.sin(math.pi * (tt + 0.02) / 0.135))
    p = p + lo.cs(0, 1)[None, None] / np.linalg.norm(lo.cs(0, 1)) * (np.minimum(tt, 0) * lo.length)[..., None]
    s = slab(p, 0.0022, -1, True, np.stack(np.meshgrid(np.arange(nu + 1) / nu, np.linspace(1, 0, 7)), -1))
    _ = (
        Mesh()
        .add(s.v, s.f, warm(s.v), s.u, s.lining, mirror=mir)
        .out(ctx=ctx, name="top_band" + side, mats=[top_paint.band(), m.ivory_in], outline=0.0020, line=WL, sharp=50)
    )
    q = np.linspace(0, TAU, 90)
    a = lo.point(q, 0.005, 0.0030)
    ax_ = unit(lo.cs(0, 1))
    o = unit(lo.point(q, 0.005, 0.02) - lo.point(q, 0.005, 0))
    ls = 0.0135 + 0.0040 * np.maximum(np.sin(q), 0) - 0.002 * np.maximum(-np.sin(q), 0)
    r, ph_ = ruffle(
        arr=a,
        ds=o * 0.84 - ax_ * 0.54,
        ns=o * 0.54 + ax_ * 0.84,
        l_all=ls,
        lam=0.0175,
        seed=sd + 2,
        amp=0.26,
        over=0.05,
        drop=0.10,
        flare=0.0,
        nv=6,
        spw=13,
        lean=0.35,
        pinch=0.15,
    )
    _ = frill(
        ctx=ctx,
        name="top_bandfrill" + side,
        mats=[m.frill, m.ivory_in],
        w=warm,
        ps=r,
        out=1,
        ph=ph_,
        closed=True,
        mirror=mir,
        outline=0.0015,
        line=SEAM,
    )
    # cuff frill over the hand
    a = lo.point(q, 0.985, -0.0006)
    ax_ = unit(lo.cs(1, 1))
    o = unit(lo.point(q, 1, 0.02) - lo.point(q, 1, 0))
    ls = 0.0400 - 0.0045 * np.cos(q)
    r, ph_ = ruffle(
        arr=a,
        ds=ax_ * 0.80 + o * 0.60,
        ns=o * 0.80 - ax_ * 0.60,
        l_all=ls,
        lam=0.0218,
        seed=sd + 3,
        amp=0.34,
        over=0.080,
        drop=0.10,
        flare=0.02,
        nv=9,
        spw=16,
        lean=0.35,
        vary=0.42,
        jit=0.38,
        p=0.9,
    )
    _ = frill(
        ctx=ctx,
        name="top_cuff" + side,
        mats=[m.frill, m.ivory_in],
        w=warm,
        ps=r,
        out=-1,
        ph=ph_,
        th=0.0013,
        closed=True,
        mirror=mir,
        outline=0.0020,
        line=WL,
    )
    lacing(ctx, m, lo, side, mir)

LACE: Final[float] = rad(66)

def lacing(ctx: Ctx, m: Cloths, lo: Tube, side: str, mir: bool) -> None:
    xs = Mesh()
    y = Mesh()
    rows = np.array([0.075, 0.175, 0.275, 0.375, 0.475])
    hw = np.interp(rows, [0.05, 0.5], [0.0185, 0.0120])

    def r(t: float) -> float:
        return float(lo.sp(t)[3])

    def at(x: float, t: float, o: float) -> F64:
        return lo.point(LACE + x / r(t), t, o)

    def cord(
        p0: tuple[float, float], p1: tuple[float, float], o0: float, rr: float = 0.00165, dive: bool = True
    ) -> None:
        k = np.array([0, 0.03, 0.08, *np.linspace(0.16, 0.84, 9), 0.92, 0.97, 1.0])
        x = p0[0] + (p1[0] - p0[0]) * k
        t = p0[1] + (p1[1] - p0[1]) * k
        e = np.minimum(k, 1 - k) if dive else np.minimum(k, 0.5)
        ps = np.array(
            [
                at(a, b, -0.0018 + 0.0036 * float(ss(0, 0.10, g)) + o0 * math.sin(math.pi * c) ** 2)
                for a, b, c, g in zip(x, t, k, e)
            ]
        )
        vs, fs, us = tube(ps, ngon(6), rr, up=ps[7] - lo.cs(t[7]))
        us[:, 1] *= np.linalg.norm(np.diff(ps, axis=0), axis=1).sum() / 0.0066
        # braided cord: it comes out of one eyelet and dives into the next
        _ = xs.add(vs, fs, warm(vs), us, mirror=mir, dk=np.repeat(0.85 * (1 - ss(0, 0.12, e)), 6))

    for i in range(len(rows) - 1):
        for s_ in (1, -1):
            cord((-s_ * hw[i], rows[i]), (s_ * hw[i + 1], rows[i + 1]), 0.0030 if (s_ > 0) == (i % 2 == 0) else 0.0008)
    cord((-hw[0], rows[0]), (hw[0], rows[0]), 0.0008)
    cord((hw[-1], rows[-1]), (-0.0006, 0.560), 0.0008, dive=False)
    cord((-hw[-1], rows[-1]), (0.0006, 0.560), 0.0026, dive=False)
    for i in range(len(rows)):
        for s_ in (1, -1):
            c = at(s_ * hw[i], rows[i], 0.0006)
            n = unit(c - lo.cs(rows[i]))
            v, f, u = ringlet(c, n, 0.0026, 0.00085)
            _ = y.add(v, f, warm(v), u, mirror=mir)

    # little knot, links and a drop charm down to the cuff
    def ring(t: float, x: float, a: float, b: float, turn: float, rr: float = 0.0009) -> None:
        c = at(x, t, 0.0022)
        n = unit(c - lo.cs(t))
        d = unit(lo.cs(t, 1))
        s_ = np.cross(d, n)
        q = np.arange(12) * TAU / 12
        ca, sa = math.cos(turn), math.sin(turn)
        e = s_ * ca + n * sa
        p = c + d * (a * np.cos(q))[:, None] + e * (b * np.sin(q))[:, None]
        vs, fs, us = tube(p, ngon(5), rr, up=n, closed=True)
        _ = y.add(vs, fs, warm(vs), us, mirror=mir)

    ring(0.585, -0.0030, 0.0038, 0.0026, 0.2, 0.0011)
    ring(0.585, 0.0030, 0.0038, 0.0026, -0.2, 0.0011)
    for k, t in enumerate((0.625, 0.665, 0.705, 0.745)):
        ring(t, 0, 0.0042, 0.0025, 0.35 if k % 2 else 1.15)
    c = at(0, 0.835, 0.0010)
    n = unit(c - lo.cs(0.835))
    v, f, u, dk = sunbutton(c, n, 0.0064, 0.0032, nu=48)
    _ = y.add(v, f, warm(v), u, mirror=mir, dk=dk)  # sun charm at the end of the chain
    _ = xs.out(ctx, "top_lace" + side, m.cord, outline=0.0011)
    _ = y.out(ctx, "top_eyelets" + side, m.gold, outline=0.0010)

# ------------------------------------------------------------------ capelet
def bez(a: F64, b: F64, c: F64, d: F64, t: F64) -> F64:
    t = t[..., None]
    return a * (1 - t) ** 3 + 3 * b * t * (1 - t) ** 2 + 3 * c * t * t * (1 - t) + d * t**3

NC: Final[int] = 7
NN: Final[int] = 6

@final
class Cape:
    """left half: s 0..1 from the front edge round the arm to the back edge, t 0..1 from the yoke seam to the hem"""

    def __init__(self, b: Torso, tf: PchipInterpolator) -> None:
        a = np.radians([50, 66, 80, 90, 102, 121, 142, 161])
        k = np.linspace(0, 1, 8)
        th = PchipInterpolator(k, a)
        q = np.linspace(0, 1, 64)
        c0 = b.off(th(q), tf(th(q)) - 0.028, 0.0008)
        self.center: CubicSpline = CubicSpline(q, c0)
        e = b.off(th(q), tf(th(q)), 0.0022)
        self.spread: CubicSpline = CubicSpline(q, e)
        self.d0: CubicSpline = CubicSpline(q, unit(e - c0))
        hs = np.array(
            [
                (0, 0.1190, -0.0430, 1.3030),
                (0.12, 0.1480, -0.0470, 1.2915),
                (0.27, 0.1920, -0.0360, 1.2750),
                (0.42, 0.2235, -0.0050, 1.2625),
                (0.53, 0.2325, 0.0250, 1.2560),
                (0.65, 0.2235, 0.0620, 1.2430),
                (0.78, 0.1810, 0.0985, 1.2330),
                (0.90, 0.1150, 0.1120, 1.2350),
                (1.0, 0.0450, 0.1035, 1.2480),
            ]
        )
        self.hem: CubicSpline = CubicSpline(hs[:, 0], hs[:, 1:])
        rng = np.random.default_rng(17)
        self.fd: Folds = Folds(
            [
                Groove(
                    u=x + rng.normal(0, 0.008),
                    w=rng.uniform(0.017, 0.027),
                    d=rng.uniform(0.0024, 0.0038),
                    v1=0.34,
                    v0=rng.uniform(0.56, 0.90),
                    v2=0.17,
                    sl=rng.uniform(-0.05, 0.05),
                    cr=0.45,
                )
                for x in np.arange(0.05, 0.97, 0.076)
            ]
        )

    def point(self, q: float | F64, t: float | F64) -> F64:
        q, t = np.broadcast_arrays(np.asarray(q, float), np.asarray(t, float))
        a = self.center(q)
        d = self.hem(q)
        e = self.spread(q)
        lat = np.exp(-(((q - 0.47) / 0.30) ** 2))
        b = e + self.d0(q) * (0.006 + 0.004 * lat)[..., None] + lat[..., None] * np.array([0.0065, 0, 0.0035])
        c = d + (b - d) * 0.44
        return bez(a, b, c, d, t)

    def grid(self, ns: int, ts: F64) -> tuple[F64, F64, F64]:
        q, t = np.meshgrid(np.linspace(0, 1, ns), ts)
        p = self.point(q, t)
        n = -gnorm(p)
        g = self.fd.disp(q, t)
        g = np.where(g < 0, g * ss(0.24, 0.46, t), g * ss(0.10, 0.24, t)) + (
            0.0042 * np.cos(TAU * 4.5 * q + 0.6) + 0.0020 * np.cos(TAU * 8.3 * q + 1.9)
        ) * ss(0.25, 1, t) * (0.55 + 0.45 * np.abs(2 * q - 1))
        return p + n * g[..., None], q, t

@final
class Under:
    """the space under the cape. In the rest pose the sleeve cap as cut stands out through the cape by up to 13 mm
    below the yoke, and the blouse has 4 mm of room at the back: what the cape hides is drawn in until there is
    room."""

    def __init__(self, c: Cape) -> None:
        g, q, t = c.grid(150, np.linspace(0, 1, 60))
        n = -gnorm(g)
        n = n * np.sign((n * (g - np.array([0.10, 0.02, 1.33]))).sum())
        self.grid, self.normals, self.q, self.t = g.reshape(-1, 3), n.reshape(-1, 3), q.ravel(), t.ravel()
        self.tree: cKDTree = cKDTree(self.grid)

    def draw_in(
        self,
        ps: F64,
        want: Callable[[F64, F64], F64],
        cu: bool = True,
        most: float = 0.022,
        blur: tuple[float, float] = (1.2, 2.0),
    ) -> F64:
        """ps (nv,nu,3): points nearer to the cape than want(q,t) move away from it. The field is smoothed, so no edge
        shows"""
        sh = ps.shape[:2]
        qs = ps.copy()
        for k in range(4):
            _d, i = self.tree.query(qs.reshape(-1, 3))
            m: F64 = self.normals[i]
            e: F64 = self.grid[i] - qs.reshape(-1, 3)
            g = (e * m).sum(1)
            lat = np.linalg.norm(e - g[:, None] * m, axis=1)
            q, t = self.q[i], self.t[i]
            a = np.clip(want(q, t) - g, 0, most) * (1 - ss(0.003, 0.018, lat)) * (g > -0.030)
            a = a.reshape(sh)
            a = gaussian_filter1d(a, blur[0], axis=0, mode="nearest")
            a = np.maximum(gaussian_filter1d(a, blur[1], axis=1, mode="wrap" if cu else "nearest"), 0.0)
            qs = qs - (m * a.reshape(-1, 1)).reshape(ps.shape) * (1.15 if k < 3 else 1.0)
            if a.max() < 4e-4:
                break
        return qs

# sleeve: 4 mm at the seam, 16 mm further down (the valleys of the cape's folds take 7 of them), 11 mm at the hem
def room(_q: F64, t: F64) -> F64:
    return 0.004 + 0.007 * ss(0, 0.16, t) + 0.005 * ss(0.10, 0.32, t) * (1 - ss(0.78, 1.0, t))

# blouse: nothing where it can be seen beside the cape
def room_behind(q: F64, t: F64) -> F64:
    return (0.003 + 0.006 * ss(0, 0.14, t)) * ss(0.04, 0.20, q) * ss(0.02, 0.13, 1 - q)

# sunbursts: s along the cape, metres above the hem, radius
MOTIF: Final[list[tuple[float, float, float]]] = [
    (0.246, 0.0565, 0.0285),
    (0.572, 0.0600, 0.0305),
    (0.848, 0.0590, 0.0280),
]

def capelet(ctx: Ctx, bs: Torso, tf: PchipInterpolator, ms: Cloths) -> None:
    c = Cape(bs, tf)
    ts = np.array([*np.linspace(0, 0.42, 15)[:-1], *np.linspace(0.42, 0.93, 8), 0.965, 1.0])
    tn = np.linspace(0, 1, NN)
    par = ["x_cape0.", "x_cape1.", "x_cape2.", "x_cape3.", "x_cape4.", "x_cape5.", "chest"]
    for m, sd in ((1, "L"), (-1, "R")):
        for k in range(NC):
            holder = par[k] + sd if par[k][-1] == "." else par[k]
            pts = c.point(k / (NC - 1), tn) * np.array([m, 1, 1])
            for j in range(NN - 1):
                _ = ctx.bone(f"x_rib{k}{j}.{sd}", holder, pts[j], pts[j + 1])
            _ = ctx.chain(
                name=f"capelet#{k if m > 0 else 2 * NC - 1 - k:02d}",
                parent=holder,
                pts=pts,
                stiff=[1.2, 0.90, 0.80, 0.90, 0.80, 0.90, 1.2][k],
                damp=0.11,
                grav=0.70,
                wind=1.15,
                radius=[0.006, 0.015, 0.015, 0.015, 0.015, 0.008, 0.006][k],
                group="capelet." + sd,
            )
    g, q, t = c.grid(92, ts)
    cm = top_paint.capelet(c.fd, g, q, t, MOTIF)
    for m, sd in ((1, "L"), (-1, "R")):
        d = np.linalg.norm(g - g[-1:], axis=2)
        uv = np.stack([q, d / 0.20], -1)
        v, fs, u, _m, rep = s = slab(g, 0.0020, -1, uv=uv)
        qs, tt = rep(q), rep(t)
        ws = {k: w * (1 - ss(0.02, 0.24, tt)) for k, w in wbody(v).items()}
        x = qs * (NC - 1)
        i = np.clip(np.floor(x).astype(int), 0, NC - 2)
        f = x - i
        f = f * f * (3 - 2 * f)
        r = ss(0.02, 0.24, tt)
        for k in range(NC):
            w = np.where(i == k, 1 - f, 0) + np.where(i + 1 == k, f, 0)
            for b, ii, ww in ctx.chain_w(f"capelet#{k if m > 0 else 2 * NC - 1 - k:02d}", tt):
                ws.setdefault(b, np.zeros(len(v)))[ii] += ww * w[ii] * r[ii]
        if m < 0:
            v = v * np.array([-1, 1, 1])
            ws = {(b if b.startswith("capelet") else flip(b)): w for b, w in ws.items()}
            fs = fs[:, ::-1]
            u = u.reshape(-1, 4, 2)[:, ::-1].reshape(-1, 2)
        xs = Mesh()
        _ = xs.add(v, fs, ws, u, s.lining)
        _ = xs.out(ctx, "top_capelet" + sd, [cm, ms.ivory_in], outline=0.0032, line=WL, sharp=50)

# ------------------------------------------------------------------ cravat and brooch
def cravat(ctx: Ctx, m: Cloths) -> None:
    kz = np.array([1.4180, 1.3960, 1.3660, 1.3380, 1.3180, 1.3050, 1.2950])
    ky = np.array([-0.0440, -0.0620, -0.0850, -0.1050, -0.1165, -0.1210, -0.1225])
    yf = CubicSpline(kz[::-1], ky[::-1])
    nu, nv = 49, 23
    u, v = np.meshgrid(np.linspace(-1, 1, nu), np.linspace(0, 1, nv))
    a = np.abs(u)
    zh = 1.3075 + 0.0205 * a - 0.0030 * np.sin(math.pi * np.clip(a, 0, 1))
    z = 1.4180 + (zh - 1.4180) * v
    ws = 0.0100 + (0.0455 - 0.0100) * v**1.05
    ps = np.stack([u * ws, yf(z), z], -1)
    n = unit(np.stack([0 * z, -np.ones_like(z), yf(z, 1)], -1))
    dep = (
        0.0062 * np.cos(np.clip((a - 0.50) / 0.50, -1, 1) * math.pi / 2) ** 1.15
        - 0.0090 * np.exp(-((a / 0.075) ** 2)) * (1 - 0.92 * ss(0.58, 0.80, v))
        + 0.0016 * np.cos(a * math.pi * 3.1)
    ) * (0.40 + 0.70 * v)
    ps = ps + n * (dep + 0.0012 * np.sin(u * 8 + 1.2) * v)[..., None]
    for k, x in enumerate((-1, 0, 1)):
        zz = np.linspace(1.4180, 1.3075 + 0.0205 * abs(x), 6)
        w = (1.4180 - zz) / (1.4180 - zz[-1])
        _ = ctx.chain(
            name=f"cravat#{k}",
            parent="chest",
            pts=np.stack([x * (0.0085 + 0.031 * w), yf(zz) - 0.002, zz], 1),
            stiff=1.0,
            damp=0.12,
            grav=0.35,
            wind=0.75,
            radius=0.004,
            group="cravat",
            collide=False,
        )
    s = slab(ps, 0.0026, -1, uv=np.stack([u * 0.5 + 0.5, 1 - v], -1))
    q, vv = s.rep(u) + 1, s.rep(v)
    i = np.clip(np.floor(q).astype(int), 0, 1)
    f = q - i
    r = ss(0.03, 0.30, vv)
    w_all = {k: w * (1 - r) for k, w in wbody(s.v).items()}
    for k in range(3):
        w = np.where(i == k, 1 - f, 0) + np.where(i + 1 == k, f, 0)
        for b, ii, ww in ctx.chain_w(f"cravat#{k}", vv):
            w_all.setdefault(b, np.zeros(len(s.v)))[ii] += ww * w[ii] * r[ii]
    cloth = top_paint.cravat(
        uu=np.linspace(0, 1, nu),
        vr=np.linspace(0, 1, nv),
        d=way_to(resample(ps[-1], 1500), ps),
        w1=lambda v: 0.0100 + 0.0355 * v**1.05,
        al=lengths(ps[-1]),
    )
    _ = (
        Mesh()
        .add(s.v, s.f, w_all, s.u, s.lining)
        .out(ctx=ctx, name="top_cravat", mats=[cloth, m.black_in], outline=0.0028, sharp=50)
    )

def brooch(ctx: Ctx, m: Cloths) -> None:
    c: Point = (0, -0.0440, 1.4300)
    axis: Point = (0, -0.88, 0.47)
    try:
        flower.sunflower(ctx, "brooch", c, axis, 0.0330, "chest", seed=4)
    except Exception as e:
        say("brooch: fallback flower", e)
        x = Mesh()
        n = unit(np.array(axis))
        u = unit(np.array([0, 0, 1.0]) - n * n[2])
        s_ = np.cross(u, n)
        for k in range(16):
            a = TAU * k / 16
            d = s_ * math.sin(a) + u * math.cos(a)
            v, f, us = tube(
                ps=np.array([np.array(c) + d * r + n * 0.004 for r in (0.006, 0.016, 0.026, 0.033)]),
                sec=ngon(8),
                rx=[0.0025, 0.0045, 0.004, 0.0004],
                ry=[0.002, 0.003, 0.002, 0.0003],
                up=n,
            )
            _ = x.add(v, f, "chest", us)
        _ = x.out(ctx, "brooch_petals", m.orange, outline=0.0012)
        v, f, us = dome(c, n, 0.0085, 0.009)
        _ = Mesh().add(v, f, "chest", us).out(ctx, "brooch_dome", m.gold, outline=0.0012)

# ------------------------------------------------------------------ peplum and waist jewellery
def surf(th: float | F64, z: float | F64, o: float | F64) -> F64:
    """peplum layers: slip under the corset's lower edge, then follow the skirt"""
    z = np.asarray(z, float)
    return top_shape.waist_xyz(th, z, np.asarray(o) * ss(1.1690, 1.1500, z) - 0.0012 * ss(1.1500, 1.1690, z))

def th_of(x: float, z: float, o: float = 0.004) -> float:
    """angle at which the peplum surface shows the front-view position x"""
    a = np.linspace(-math.pi / 2, math.pi / 2, 721)
    return np.interp(x, surf(a, np.full(721, float(z)), o)[:, 0], a)

@final
class Path3:
    """polyline on a cloth surface with normals: for piping and chains"""

    def __init__(self, ps: F64, ns: F64) -> None:
        self.points: F64 = ps
        self.normals: F64 = unit(ns)
        self.tangents: F64 = unit(np.gradient(ps, axis=0))
        self.sides: F64 = np.cross(self.tangents, self.normals)

    def shift(self, side: float = 0.0, up: float = 0.0) -> Path3:
        return Path3(
            ps=self.points + self.sides * np.asarray(side, float).reshape(-1, 1) + self.normals * up, ns=self.normals
        )

BAND: Final[Points] = [(-1, -0.25), (-1, 0.35), (-0.45, 1), (0.45, 1), (1, 0.35), (1, -0.25)]

def pipe(x: Mesh, p: Path3, w: float | F64, h: float, ws: Skin = wbody) -> None:
    v, f, u = tube(p.points, BAND, np.asarray(w, float) / 2, h, frame=(p.sides, p.normals))
    u[:, 1] *= np.linalg.norm(np.diff(p.points, axis=0), axis=1).sum() / 0.0017
    _ = x.add(v, f, ws(v), u)  # uv counts the turns of the gold thread

def panel(
    xs: Mesh,
    ei: Points,
    eo: Points,
    o: float,
    g: Mesh,
    nq: int = 15,
    nr: int = 26,
    th: float = 0.0016,
    sink: bool = False,
    tip: bool = False,
    fall: float = 0.0,
) -> None:
    """cloth panel between an inner and an outer edge, both given as (theta,z) polylines from top to bottom; g
    receives the gold piping of both edges.
    sink: the lower end dips under the skirt's own band (no visible cut); tip: both edges meet in a point; fall: the
    outer edge lies that much lower (slips under its neighbour)"""
    r = np.linspace(0, 1, nr)

    def f(e: Points) -> F64:
        p: F64 = np.asarray(e, float)
        way = arc_param(p * np.array([0.10, 1.0]))
        return np.stack([PchipInterpolator(way, x)(r) for x in columns(p)], 1)

    i, es = f(ei), f(eo)
    q = np.linspace(0, 1, nq)[None, :, None]
    a = i[:, None] * (1 - q) + es[:, None] * q
    dip = ss(0.80, 1.0, r) if sink else 0 * r
    oo = (o - (o + 0.0014) * dip)[:, None] - fall * ss(0.30, 0.85, q[..., 0])
    ps = surf(a[..., 0], a[..., 1], oo)
    n = gnorm(ps)
    # outwards = away from the axis of the waist
    s_ = np.sign((n * (ps - np.array([0, -0.028, 0]) - ps * np.array([0, 0, 1]))).sum())
    s = slab(
        ps=ps,
        th=(th * (1 - 0.8 * dip))[:, None] * np.ones((1, nq)),
        out=int(s_),
        uv=np.stack(np.broadcast_arrays(q[..., 0], 1 - r[:, None]), -1),
    )
    t = s.rep((ss(0, 0.02, r) * (1 - (ss(0.60, 0.92, r) if sink else 0 * r)))[:, None] * np.ones((1, nq)))
    _ = xs.add(s.v, s.f, wlow(s.v), s.u, s.lining, ts=np.maximum(t, 0.02))
    wd = np.linalg.norm(ps[:, 0] - ps[:, -1], axis=1)
    for k in (0, nq - 1):
        p = Path3(ps[:, k], n[:, k] * s_)
        mid = ps[:, nq // 2] - ps[:, k]
        d = np.sign((p.sides * mid).sum())
        n1 = int(np.argmax(wd < 0.0125)) if tip and (wd < 0.0125).any() else nr
        q_ = Path3(p.points[2:n1], p.normals[2:n1])
        pipe(g, q_.shift(d * 0.0042, 0.0001), 0.0019, 0.0008, ws=wlow)
        n2 = n1 if not sink else int(nr * 0.72)
        q_ = Path3(p.points[2:n2], p.normals[2:n2])
        tw = 0.0008 * np.minimum(1, (n2 - 2 - np.arange(n2 - 2)) / 6.0 if sink else 1.0)
        pipe(g, q_.shift(d * 0.0080, 0.0001), np.maximum(tw, 0.00008), 0.0005, ws=wlow)

def peplum(ctx: Ctx, m: Cloths) -> tuple[bpy.types.Object, F64]:
    xs = Mesh()
    g = Mesh()
    th = np.linspace(rad(40), rad(320), 100)
    v = np.linspace(0, 1, 7)
    a_all = np.abs((th + math.pi) % TAU - math.pi)
    lo = np.interp(
        np.degrees(a_all), [40, 60, 80, 100, 130, 165, 180], [1.124, 1.110, 1.104, 1.104, 1.110, 1.114, 1.110]
    )
    zs = 1.1740 + (lo - 1.1740)[None] * v[:, None]
    ths = np.broadcast_to(th, zs.shape)
    ps = surf(ths, zs, 0.0034)
    s = slab(ps, 0.0014, -1)
    _ = xs.add(
        vs=s.v,
        f_all=s.f,
        w_all=wlow(s.v),
        u=s.u,
        ms=s.lining,
        ts=s.rep(np.maximum(ss(0, 0.1, np.broadcast_to(v[:, None], zs.shape)), 0.02)),
    )
    p = Path3(ps[-1], -gnorm(ps)[-1])
    d = np.sign((p.sides * (ps[0] - ps[-1])).sum())
    pipe(g, p.shift(d * 0.0040, 0.0001), 0.0018, 0.0008, ws=wlow)
    pipe(g, p.shift(d * 0.0076, 0.0001), 0.0008, 0.0005, ws=wlow)

    def e(ls: list[tuple[float, float]], o: float) -> list[tuple[float, float]]:
        return [(th_of(x, z, o), z) for x, z in ls]

    def band(sd: int, inner: bool) -> list[tuple[float, float]]:  # edge of the diagonal band as (theta,z)
        c, w = top_shape.band_path(1, 9, 1.088, 1.054, 0.0045)
        n = unit(np.stack([c[:, 0] / 0.12**2, (c[:, 1] + 0.028) / 0.10**2, 0 * w + 4.0], 1))
        t = unit(np.gradient(c, axis=0))
        s_ = unit(np.cross(t, n))
        s_ *= np.sign(s_[:, :1])
        q = c + s_ * (w * (-1 if inner else 1) - 0.0020)[:, None]
        return [(sd * th_of(a[0], a[2], 0.0045), a[2]) for a in q[::4]]

    # her right: broad panel that narrows into the band
    panel(
        xs=xs,
        ei=e([(0.008, 1.1740), (-0.0175, 1.1390), (-0.0415, 1.1120)], 0.0060) + band(-1, True),
        eo=[(-a, z) for a, z in e([(0.0600, 1.1740), (0.0785, 1.1420), (0.0945, 1.1140)], 0.0060)] + band(-1, False),
        o=0.0060,
        g=g,
        sink=True,
    )
    # her left: band from the hip, and the pointed panel that crosses over the centre
    panel(
        xs=xs,
        ei=e([(0.034, 1.1740), (0.050, 1.1390), (0.060, 1.1120)], 0.0060) + band(1, True),
        eo=e([(0.0600, 1.1740), (0.0785, 1.1420), (0.0945, 1.1140)], 0.0060) + band(1, False),
        o=0.0060,
        g=g,
        sink=True,
    )
    panel(
        xs=xs,
        ei=e([(-0.0410, 1.1740), (-0.0175, 1.1390), (0.0035, 1.1090), (0.0250, 1.0780), (0.0460, 1.0490)], 0.0078),
        eo=e([(0.0800, 1.1740), (0.0860, 1.1390), (0.0800, 1.1090), (0.0640, 1.0780), (0.0475, 1.0480)], 0.0078),
        o=0.0078,
        g=g,
        tip=True,
        fall=0.0046,
    )
    o = xs.out(ctx, "top_peplum", [m.peplum, m.black_in], outline=0.0028, taper=True, sharp=50)
    _ = g.out(ctx, "top_peplum_trim", m.pipe, outline=0.0009)
    return o, np.concatenate(xs.verts)

def th_c(x: float, z: float) -> float:
    a = np.linspace(0, math.pi / 2, 361)
    return np.interp(x, corset_point(a, np.full(361, z))[:, 0], a)

def corset_parts(ctx: Ctx, m: Cloths) -> None:
    g = Mesh()
    b = Mesh()
    for x in (-1, 1):
        z = np.linspace(1.0, 0.0, 24)
        a = np.array([th_c(0.0503, 1.20)] * 24)
        zz = zbot(a) + 0.0012 + (ztop(a) - zbot(a) - 0.0024) * z
        a = np.array([th_c(0.0510 - 0.0016 * (1 - q), k) for q, k in zip(z, zz)])
        ps = corset_point(x * a, zz, 0.0012)
        n = unit(corset_point(x * a, zz, 0.01) - ps)
        p = Path3(ps, n)
        d = -np.sign((p.sides[:, 0] * x).sum())
        pipe(g, p.shift(0, 0.0001), 0.0019, 0.0009)
        pipe(g, p.shift(-d * 0.0036, 0.0001), 0.0008, 0.0005)
        for z0 in (1.2165, 1.1745):
            a = th_c(0.0400, z0)
            c = corset_point(x * a, z0, 0.0006)
            n = corset_point(x * a, z0, 0.01) - c
            v, f, u, dk = sunbutton(c, n, 0.0072, 0.0044)
            _ = b.add(v, f, wbody(np.repeat(c[None], len(v), 0)), u, dk=dk)
    _ = g.out(ctx, "top_corset_gold", m.pipe, outline=0.0010)
    _ = b.out(ctx, "top_buttons", m.gold, outline=0.0010)

CHAINS: Final[list[F64]] = []  # paths of the chains, for the soft shade they leave on the cloth

def links(
    xs: Mesh,
    ps: F64,
    n_all: F64,
    pitch: float = 0.0092,
    a: float = 0.0067,
    b: float = 0.0041,
    r: float = 0.00105,
    phase: float = 0.65,
    nq: int = 10,
    ns: int = 5,
) -> None:
    """real chain: oval rings along the polyline ps, turned alternately about the chain direction"""
    CHAINS.append(ps)
    ls = lengths(ps)
    whole = float(ls[-1])
    n = max(2, round(whole / pitch))
    s = (np.arange(n) + 0.5) / n * whole

    def f(qs: F64, x: F64) -> F64:
        return np.stack([np.interp(x, ls, q) for q in columns(qs)], -1)

    cs = f(ps, s)
    t_ = unit(f(ps, s + 0.002) - f(ps, s - 0.002))
    nn = unit(f(n_all, s))
    q = np.arange(nq) * TAU / nq
    a = a * (whole / n) / pitch
    for k in range(n):
        t = t_[k]
        m = unit(nn[k] - t * nn[k].dot(t))
        s_ = np.cross(t, m)
        g = phase if k % 2 else phase - math.pi / 2 + 0.25
        e = s_ * math.cos(g) + m * math.sin(g)
        h = np.cross(t, e)
        c = np.sign(np.cos(q)) * np.abs(np.cos(q)) ** 0.8
        ring = cs[k] + t * (a * c)[:, None] + e * (b * np.sin(q))[:, None]
        v, fs, u = tube(ring, ngon(ns), r, up=h, closed=True)
        _ = xs.add(v, fs, wlow(v), u, dk=np.repeat(0.62 * ss(0.45, 0.95, np.abs(np.cos(q))), ns))

def over(ls: Points, o: float, n: int) -> tuple[F64, F64]:
    """smooth path over the peplum through (theta deg, z) points; returns points and normals"""
    c = CubicSpline(np.linspace(0, 1, len(ls)), np.asarray(ls, float))(np.linspace(0, 1, n))
    a = np.radians(c[:, 0])
    p = surf(a, c[:, 1], o)
    return p, unit(surf(a, c[:, 1], o + 0.01) - p + np.array([0, 0, 0.002]))

def between(a: F64, b: F64, n: int) -> F64:
    """n points in a straight line"""
    return np.linspace(a, b, n)

def jewels(ctx: Ctx, m: Cloths) -> None:
    gs = Mesh()
    os = Mesh()

    def d(x: float, z: float) -> float:
        return math.degrees(th_of(x, z, 0.010))

    # chain round the waist: swag across the front, over her right hip, round the back, down her left hip to the knot
    ps, ns = over(
        ls=[
            (d(0.0400, 1.1650), 1.1660),
            (d(0.022, 1.158), 1.1590),
            (d(-0.004, 1.1495), 1.1490),
            (d(-0.030, 1.1415), 1.1410),
            (d(-0.056, 1.139), 1.1385),
            (-62, 1.1430),
            (-80, 1.1500),
        ],
        o=0.0098,
        n=120,
    )
    links(gs, ps, ns)
    ps, ns = over(
        ls=[
            (-80, 1.1500),
            (-100, 1.1420),
            (-125, 1.1430),
            (-150, 1.1520),
            (-178, 1.1560),
            (-205, 1.1520),
            (-232, 1.1400),
            (-256, 1.1290),
            (-280, 1.1290),
            (-300, 1.1400),
            (-315, 1.1600),
        ],
        o=0.0082,
        n=160,
    )
    links(gs, ps, ns)
    # fan knot at her left hip under a gold bead
    x0, z0 = 0.0450, 1.1590
    a0 = th_of(x0, z0, 0.012)
    c = surf(a0, z0, 0.0195)
    n = unit(surf(a0, z0, 0.03) - surf(a0, z0, 0.01) + np.array([0, 0, 0.002]))
    u = unit(np.array([0, 0, 1.0]) - n * n[2])
    s_ = np.cross(u, n)
    q, v = np.meshgrid(np.linspace(-1, 1, 41), np.linspace(0, 1, 9))
    g = q * rad(57)
    rs = 0.0030 + (0.0262 - 0.0016 * np.cos(q * math.pi * 2.5)) * v
    pl = 0.0021 * np.cos(q * math.pi * 5) * v**0.8 + 0.0078 * np.sin(v * math.pi * 0.60) - 0.0030 * v * np.abs(q) ** 2
    ks = c + s_ * (rs * np.sin(g))[..., None] - u * (rs * np.cos(g))[..., None] + n * pl[..., None]
    nn = gnorm(ks)
    sg = int(np.sign((nn @ n).sum()))
    vs, f, us, _m, _rep = slab(ks, 0.0013, sg, uv=np.stack([q * 0.5 + 0.5, 1 - v], -1))
    # it bends with the peplum it lies on; stiff on the hips it sinks 3 cm into it when she kneels
    _ = os.add(vs, f, wlow(vs), us)
    for k, e in ((0, 1), (40, -1)):
        p = Path3(ks[1:, k], nn[1:, k] * sg)
        dd = np.sign((p.sides * (ks[1:, 20] - ks[1:, k])).sum())
        pipe(gs, p.shift(dd * 0.0012, 0.0001), 0.0013, 0.0008, ws=wlow)
    p = Path3(ks[-1], nn[-1] * sg)
    dd = np.sign((p.sides * (ks[0] - ks[-1])).sum())
    pipe(gs, p.shift(dd * 0.0015, 0.0001), 0.0011, 0.0006, ws=wlow)
    for zz, rr in ((0.0010, 0.0046), (0.0076, 0.0030)):
        vs, f, us = dome(c + u * zz + n * 0.0012, n, rr, rr * 0.95, nu=14, nv=4)
        _ = gs.add(vs, f, wlow(np.repeat(c[None], len(vs), 0)), us)
    # three gold strands from the corset over the hip
    for k in range(3):
        ps, ns = over(
            ls=[
                (47 + 2 * k, 1.1720 - 0.001 * k),
                (44 + 2.5 * k, 1.1540 - 0.0030 * k),
                (52 + 2 * k, 1.1355 - 0.0036 * k),
                (66 + k, 1.1220 - 0.0030 * k),
                (84, 1.1190 - 0.0030 * k),
                (104, 1.1270 - 0.0028 * k),
                (124, 1.1420 - 0.002 * k),
            ],
            o=0.0092 + 0.0010 * (k % 2),
            n=60,
        )
        vs, f, us = tube(ps, ngon(6), 0.00125, up=ns[0])
        _ = gs.add(vs, f, wlow(vs), us)
    # thin orange cords: loops that swing
    for k, (a, b, bot, o) in enumerate(
        [
            ((d(0.0560, 1.150), 1.1500), (74, 1.1235), 1.0920, 0.0105),
            ((d(0.0585, 1.147), 1.1470), (80, 1.1190), 1.0735, 0.0125),
            ((74, 1.1235), (103, 1.1230), 1.0850, 0.0105),
        ]
    ):
        w = np.linspace(0, 1, 49)
        a_all, b_ = np.array(a, float), np.array(b, float)
        zz = a_all[1] + (b_[1] - a_all[1]) * w - (min(a_all[1], b_[1]) - bot) * (1 - np.abs(2 * w - 1) ** 2.5)
        tt_ = a_all[0] + (b_[0] - a_all[0]) * (w + 0.045 * np.sin(TAU * w))
        ps = surf(np.radians(tt_), zz, o)
        vs, f, us = tube(ps, ngon(6), 0.00118, up=(0, -1, 0))
        top = ps[[0, -1]].mean(0)
        low = ps[ps[:, 2].argmin()]
        nm = f"topcord{k}"
        _ = ctx.chain(nm, "hips", between(top, low, 5), stiff=0.20, damp=0.10, grav=1.0, wind=0.7, radius=0.004)
        y = np.clip((top[2] - vs[:, 2]) / (top[2] - low[2]), 0, 1)
        r_ = ss(0.0, 0.35, y)
        ws = {i: x * (1 - r_) for i, x in wlow(vs).items()}
        for i, ii, ww in ctx.chain_w(nm, y):
            ws[i] = np.zeros(len(vs))
            ws[i][ii] = ww * r_[ii]
        _ = os.add(vs, f, ws, us)
    # hook, short chain and little orange charm on her right hip
    top = surf(th_of(-0.0490, 1.1610, 0.010), 1.1610, 0.0085)
    ps, ns = over([(d(-0.0490, 1.161), 1.1610), (d(-0.0575, 1.146), 1.1460), (d(-0.0655, 1.131), 1.1310)], 0.0110, 20)
    links(gs, ps, ns, pitch=0.0066, a=0.0047, b=0.0028, r=0.0008)
    vs, f, us = dome(top, ns[0], 0.0036, 0.0030, nu=12, nv=3)
    _ = gs.add(vs, f, wlow(vs), us)
    qs, n2 = over([(d(-0.0655, 1.131), 1.1300), (d(-0.0710, 1.1190), 1.1190), (d(-0.0750, 1.1090), 1.1080)], 0.0125, 8)
    nm = "hipcharm"
    _ = ctx.chain(nm, "hips", between(qs[0], qs[-1], 4), stiff=0.15, damp=0.08, grav=1.0, wind=0.8, radius=0.005)

    def wc(vs: F64) -> Weights:
        w_all: Weights = {}
        for i, ii, ww in ctx.chain_w(nm, np.clip((qs[0][2] - vs[:, 2]) / (qs[0][2] - qs[-1][2]), 0, 1)):
            w_all[i] = np.zeros(len(vs))
            w_all[i][ii] = ww
        return w_all

    n = n2[2]
    u = unit(np.array([0, 0, 1.0]) - n * n[2])
    s_ = np.cross(u, n)
    for k in range(6):
        a = TAU * k / 6
        e = s_ * math.sin(a) + u * math.cos(a)
        vs, f, us = tube(
            ps=np.array([qs[2] + e * r - n * 0.001 for r in (0.0012, 0.0036, 0.0060)]),
            sec=ngon(6),
            rx=[0.0012, 0.0024, 0.0004],
            ry=[0.0010, 0.0018, 0.0004],
            up=n,
        )
        _ = os.add(vs, f, wc(vs), us)
    vs, f, us = dome(qs[2], n, 0.0022, 0.0026, nu=10, nv=3)
    _ = gs.add(vs, f, wc(vs), us)
    vs, f, us = tube(qs[3:], ngon(6), [0.0009, 0.0010, 0.0016, 0.0024, 0.0006], up=n)
    _ = gs.add(vs, f, wc(vs), us)
    _ = gs.out(ctx, "top_jewels", m.gold, outline=0.0010)
    _ = os.out(ctx, "top_knot", m.orange, outline=0.0014)

def under(o: bpy.types.Object, vs: F64, paths: list[F64], k: float = 0.72, r: float = 0.0060) -> None:
    """soft contact shade on the cloth o (vertices vs) along chains that lie on it"""
    d = way_to(np.concatenate([resample(p, max(8, len(p))) for p in paths]), vs)
    dark(o, k * np.exp(-((np.maximum(d - 0.0035, 0) / r) ** 2)))

def build(ctx: Ctx) -> None:
    b = Torso()
    tf, _ = yoke_line(b)
    ks = Cape(b, tf)
    u_ = Under(ks)
    helpers(ctx, [ks.point(k / (NC - 1), 0.0) for k in range(len(FOLLOW))])
    costume_fx.hook(ctx)
    bow.hairbow(ctx)
    m = materials()
    c = Chest(b)
    blouse(ctx, b, u_)
    yoke(ctx, b, m)
    bib(ctx, c, m)
    armhole_frill(ctx, b, tf, m)
    jabot(ctx, c, m)
    collar(ctx, m)
    corset(ctx, m)
    cravat(ctx, m)
    brooch(ctx, m)
    capelet(ctx, b, tf, m)
    for sd in "LR":
        sleeve(ctx, m, sd, u_)
    o, v = peplum(ctx, m)
    corset_parts(ctx, m)
    CHAINS.clear()
    jewels(ctx, m)
    under(o, v, CHAINS)
