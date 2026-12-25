from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from itertools import pairwise
import math
from math import radians as rad
from typing import Final, Literal, NamedTuple, final, overload

from char.lib import bow, costume_fx, flower, raise_psd, stitch, toon
from char.lib.rig import Ctx
from char.modules import skirt, top_cloth, top_paint, top_shape, top_tex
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
    gnorm,
    lengths,
    ngon,
    resample,
    ringlet,
    sheet_faces,
    ss,
    sunbutton,
    tube,
    unit,
)
from char.modules.top_relief import (
    Before,
    Crease,
    EdgeCord,
    Net,
    beads,
    cloth,
    cord,
    crease,
    gathers,
    hem_rows,
    ink,
    outward,
    relief,
    ridge,
    sunburst,
)
from common.bl import driver, pose, setup, skeleton
from common.kinds import F64, Bools, Ints, Point
from common.say import say

import bpy
import numpy as np
from scipy.interpolate import CloughTocher2DInterpolator, CubicSpline, PchipInterpolator, RegularGridInterpolator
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
    peplum: top_paint.Painted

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

def zbot(th: float | F64) -> F64:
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
BACK: Final[float] = 0.0044  # half width of the blouse's closing at the back

@final
class Chest:
    """points over the front of the torso addressed by (x,z)"""

    def __init__(self, front: CloughTocher2DInterpolator) -> None:
        """front: (x,z) -> y of what lies there, see Torso.front_y"""
        self.f: CloughTocher2DInterpolator = front

    @classmethod
    def over(cls, cloth: F64) -> Chest:
        """cloth: points of the garment that lies there"""
        return cls(CloughTocher2DInterpolator(cloth[:, [0, 2]], cloth[:, 1]))

    def point(self, x: F64, z: F64, o: float | F64 = 0.0) -> tuple[F64, F64]:
        """points o metres over it, and its normals"""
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

def blouse(ctx: Ctx, b: Torso, u_: Under) -> Chest:
    """Returns the front of its cloth without the small folds, for what lies on it"""
    i9, i11 = float(b.t[9]), float(b.t[11])
    # the picture belongs to these rows
    t0 = np.concatenate(
        [
            np.linspace(0.14, 0.50, 9)[:-1],
            np.linspace(0.50, i9, 14)[:-1],
            np.linspace(i9, i11 + 0.035, 23),
        ]
    )
    # columns: closer over the chest than under the capes, and along the closing
    a = np.linspace(0, math.pi, 2001)
    g = 1 / (1 + 0.45 * ss(1.55, 1.95, a) - 0.30 * ss(2.9, 3.0, a))
    e = math.pi - np.array([0.0068, 0.0054, 0.0047, 0.0041, 0.0033, 0.0021, 0.0012, 0.0006]) / 0.088
    g = np.concatenate([np.zeros(1), np.cumsum(g[1:] + g[:-1])])
    a = np.interp(np.linspace(0, float(np.interp(float(e[0]), a, g)), 178), g, a)
    a = np.concatenate([a[:-1], e, np.array([math.pi])])
    th = np.concatenate([a, TAU - a[-2:0:-1]])
    nu = len(th)
    c = np.cos(th)
    amp = np.where(c > 0, 0.0045 + (0.0128 - 0.0045) * np.abs(c) ** 1.3, 0.0045 + 0.0045 * np.abs(c))
    sink = 0.0045 * amp / 0.0128  # the bag hangs lower than the cloth it is made of
    # rows: close together where the cloth turns in under the edge of the bag, 3 mm above the corset
    a = (th + math.pi) % TAU - math.pi
    q = np.linspace(0.5, i11 + 0.035, 400)
    h = b.point(th[:, None], q[None])[..., 2] - (ztop(a) + sink)[:, None] - 0.0034
    edge = np.array([np.interp(0.0, -z, q) for z in h])
    e = 0.0052 / b.length
    tuck = 6 + 51 + 7  # the row where it begins to turn in
    tt = np.concatenate(
        [
            np.linspace(0.14, 0.42, 7)[:-1, None] * np.ones(nu),
            np.linspace(0.42, edge - 2.6 * e, 52)[:-1],
            np.linspace(edge - 2.6 * e, edge - e, 8)[:-1],
            np.linspace(edge - e, edge + e, 19),
            np.linspace(edge + e, i11 + 0.035 + 0 * edge, 8)[1:],
        ]
    )
    ths = np.broadcast_to(th, tt.shape)
    front = (ths + math.pi) % TAU - math.pi
    ps = b.point(ths, tt)
    n = b.normal(ths, tt)
    h = ps[..., 2] - ztop(front)
    bag = ss(-0.005, 0.011, h) * (1 - 0.85 * ss(0.014, 0.062, h))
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
    cloth_, p = top_paint.blouse(b, f, t0, ztop)
    g = f.disp(front * 0.088, h) * ss(-0.012, 0.004, h)
    ps = ps + n * (bag * amp)[..., None]
    k = (np.abs(front) < 1.9) & (h > 0.010) & (ps[..., 1] < 0.02)
    chest = Chest.over((ps + n * g[..., None])[k])

    def up(t: F64) -> F64:
        """place of a row on the picture"""
        return 1 - (t - t0[0]) / (t0[-1] - t0[0])

    # painted folds: they stay below what lies on the chest
    round_ = (ths / TAU + 0.5) % 1.0
    folds = top_cloth.drape(p, round_, up(tt), 0.42, 0.0032, 0.0029)
    # the two princess seams, wide enough for the net
    folds = folds + top_cloth.drape(
        p=p,
        u=round_,
        v=up(tt),
        gain=0.20,
        tall=0.0010,
        narrow=0.0025,
        pick=lambda o: o.w < 0.0029,
        least=0.0046,
    )
    folds = folds * ss(-0.010, 0.002, h)
    q = np.abs((ths - math.pi) * 0.088)
    slit = top_cloth.lip(q, BACK, 0.0008, 0.0005) - 0.0006 * np.exp(-((q / 0.0007) ** 2))
    folds = folds * ss(BACK, 0.016, q) + slit * ss(1.352, 1.342, ps[..., 2])
    g = g * ss(0, 0.012, q)
    ps = ps + n * (g + folds)[..., None]
    ps[..., 2] -= bag * sink
    _roll_in(ps, tuck, front[0], (folds + g)[tuck])
    mir = np.array([-1.0, 1, 1])
    ps = np.where(
        ps[..., :1] > 0,
        u_.draw_in(ps, room_blouse, blur=(2.4, 4.0)),
        u_.draw_in(ps * mir, room_blouse, blur=(2.4, 4.0)) * mir,
    )  # under both halves
    v = ps.reshape(-1, 3)
    fc, ic = sheet_faces(len(tt), nu, True, True)
    rows = np.concatenate([up(tt), up(tt[:, :1])], 1)
    uv = np.stack([np.broadcast_to(np.append(th, TAU) / TAU + 0.5, rows.shape), rows], -1)
    made = Mesh().add(v, fc, wbody(v), uv[ic[..., 0], ic[..., 1]].reshape(-1, 2))
    # small covered buttons over the slit at the back
    j = len(th) // 2
    for z in np.linspace(1.2460, 1.3300, 6):
        k = int(np.abs(ps[:, j, 2] - z).argmin())
        at = ps[k, j] + n[k, j] * 0.0004
        vs, fs, us = dome(at, n[k, j], 0.0027, 0.0017)
        _ = made.add(vs, fs, wbody(np.repeat(at[None], len(vs), 0)), np.tile(uv[k, j + 3], (len(us), 1)))
    _ = made.out(ctx, "top_blouse", cloth_, outline=0.0030, line=WL, fine=0)
    return chest

def _roll_in(ps: F64, tuck: int, a: F64, up: F64) -> None:
    """the end of the blouse rolls in over the binding from the row tuck on, the crests of the gathers (up: height of
    the folds there) hang lower, and goes down inside the corset. a: angles of the columns"""
    hang = gaussian_filter1d(np.clip(0.8 * up, -0.0016, 0.0016), 2.0, mode="wrap")
    inside = corset_point(a, ztop(a) + 0.0017, -0.0052)
    edge: F64 = ps[tuck].copy()
    above: F64 = ps[tuck - 2]
    t = unit(gaussian_filter1d(edge - above, 3.0, axis=0, mode="wrap"))
    # a quarter of an ellipse round the corner
    down = edge[:, 2] - ztop(a) - 0.0019 + 0.8 * np.minimum(hang, 0) + 0.2 * np.maximum(hang, 0)
    corner = edge + t * (down / np.maximum(-t[:, 2], 0.5))[:, None]
    p1, p2 = edge + 0.56 * (corner - edge), inside + 0.56 * (corner - inside)
    ps[tuck : tuck + 19] = [
        edge * (1 - q) ** 3 + 3 * p1 * q * (1 - q) ** 2 + 3 * p2 * q * q * (1 - q) + inside * q**3
        for q in np.linspace(0, 1, 19)
    ]
    ps[tuck + 18 :] = [corset_point(a, ztop(a) + z, -0.0052) for z in np.linspace(0.0017, -0.0120, len(ps) - tuck - 18)]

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

    def net(n: int) -> F64:
        """angles of the columns, evenly along the hem; corner and shoulder point lie exactly on one"""
        ac = np.interp(np.linspace(0, float(ls[-1]), n + 1), ls, al)
        for k in (4, 8):
            ac[np.abs(ac - a[k]).argmin()] = a[k]
        return np.concatenate([-ac[::-1], ac[1:-1]])

    def form(th: F64, r: F64) -> F64:
        return b.off(th, 0.010 + (tf(np.abs(th)) - 0.010) * r, 0.0046 + 0.0006 * ss(0.6, 1, r))

    # the picture: distances from the hem on a plain net
    th = net(82)
    r = np.array([*np.linspace(0, 0.84, 8), 0.92, 0.965, 1.0])
    hem = np.concatenate([h[::-1] * np.array([-1, 1, 1]), h])
    ths, r_ = np.meshgrid(th, r)
    d = way_to(hem, form(ths, r_))
    d = d - d[-1:]
    uu = th / TAU + 0.5
    # one column beyond the back seam on both sides
    th2 = np.concatenate([th[-1:] - TAU, th, th[:1] + TAU])
    uu2 = np.concatenate([uu[-1:] - 1, uu, uu[:1] + 1])
    d2 = np.concatenate([d[:, -1:], d, d[:, :1]], 1)
    al_ = np.interp(np.abs(th2), al, ls) * np.sign(th2)
    cloth_, p = top_paint.yoke(uu2, r, d2, al_, float(a[4]))
    # the cloth: rows along the trims, folds and gold lines where they are painted
    th = net(168)
    u = th / TAU + 0.5
    ds = top_cloth.columns(d2, uu2, u)
    lo, k = top_cloth.isorows(ds, r, top_cloth.TRIM_ROWS[::-1])
    rs = np.concatenate([np.linspace(0, 1, 13)[:-1, None] * lo[:1], lo])
    ds = np.stack([np.interp(rs[:, i], r, ds[:, i]) for i in range(len(u))], 1)
    ps = form(np.broadcast_to(th, rs.shape), rs)
    ns = gnorm(ps, True) * -1
    c = (a[4] - 0.02) / TAU
    on = ss(-0.010, 0.004, np.abs(u - 0.5) - c) * (k > 0.99)
    ring = np.linalg.norm(np.roll(ps, -1, 1) - ps, axis=2).sum(1, keepdims=True) / p.mx
    f = top_cloth.drape(p, u[None] * np.ones_like(rs), 1 - rs, 0.26, 0.0022, 0.0029, ring)
    x = ps + ns * (f * (0.25 + 0.75 * ss(0.010, 0.030, ds)) + top_cloth.trimmed(ds, on))[..., None]
    uv = np.stack(
        [np.append(u, u[0] + 1)[None] * np.ones((len(rs), 1)), 1 - np.concatenate([rs, rs[:, :1]], 1)],
        -1,
    )
    y = top_cloth.Sheet(
        ps=x,
        th=0.0020,
        out=-1,
        closed=True,
        uv=uv,
        rows=[*range(0, 13, 2), 18, 26, len(rs) - 1],
        cols=2,
        r=4,
        top=1,
        ns=ns,
    )
    _ = (
        Mesh()
        .add(y.verts, y.faces, y.carried(wbody(ps.reshape(-1, 3))), y.uvs, y.mats)
        .out(ctx, "top_yoke", [cloth_, m.ivory_in], outline=0.0017, line=SEAM, sharp=75, fine=0)
    )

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

def bib(ctx: Ctx, cs: Chest, m: Cloths) -> Chest:
    """Returns its front, for what lies on it"""
    c0 = np.linspace(-1, 1, 77)
    hem = resample(np.array([(x, 0, z) for x, z in HEM]), 77)
    r0 = np.array([*np.linspace(0, 0.9, 9), 0.95, 1.0])
    # place across, width and depth of the grooves that run out from the brooch
    grooves = (
        (-0.80, 0.05, 0.0022),
        (-0.55, 0.055, 0.0030),
        (-0.30, 0.05, 0.0030),
        (-0.10, 0.04, 0.0030),
        (0.14, 0.045, 0.0030),
        (0.36, 0.05, 0.0032),
        (0.60, 0.055, 0.0030),
        (0.84, 0.05, 0.0020),
    )

    def form(c: F64, r: F64, h: F64, up: float | F64 = 0.0) -> F64:
        """the collar from the brooch (r 0) to the hem h (r 1)"""
        tx = c * 0.0115
        tz = 1.4270 - 0.0045 * np.abs(c)
        k = np.sin(math.pi * np.clip(r * 1.02, 0, 1)) ** 0.6 * (1 - 0.75 * r)
        deep = np.zeros_like(c)
        for a, w, d in grooves:
            deep = deep + d * np.exp(-((np.abs(c - a) / w) ** 1.6))
        o = 0.0104 + 0.0030 * np.sin(math.pi * r) * (1 - np.abs(c)) + -deep * k + up
        return cs.point(tx + (h[:, 0] - tx) * r, tz + (h[:, 2] - tz) * r, o)[0]

    # the picture: distances from the hem on a plain net
    cc, r_ = np.meshgrid(c0, r0)
    ps = form(cc, r_, hem)
    d = way_to(resample(ps[-1], 2000), ps)
    u0 = c0 * 0.5 + 0.5
    cloth_, p = top_paint.bib(u0, r0, d, lengths(ps[-1]), np.arange(2, 75))
    # the cloth: rows along the trims, columns close together at both side edges
    e = np.array([0, 0.004, 0.009, 0.015, 0.023, 0.033, 0.046, 0.062])
    c = np.concatenate([-1 + e, np.linspace(-0.92, 0.92, 115), 1 - e[::-1]])
    u = c * 0.5 + 0.5
    ds = top_cloth.columns(d, u0, u)
    lo, _k = top_cloth.isorows(ds, r0, top_cloth.TRIM_ROWS[::-1], 0.60)
    rs = np.concatenate([np.linspace(0, 1, 17)[:-1, None] * lo[:1], lo])
    ds = np.stack([np.interp(rs[:, i], r0, ds[:, i]) for i in range(len(u))], 1)
    c_ = np.broadcast_to(c, rs.shape)
    # its lower half lies on the upper layer of the jabot
    lift = 0.0022 * np.exp(-((np.abs(c_) / 0.62) ** 3)) * ss(0.35, 0.90, rs)
    ps = form(c_, rs, CubicSpline(c0, hem)(c), lift)
    n = gnorm(ps) * -1
    on = ss(u0[2] - 0.004, u0[2] + 0.010, u) * ss(u0[2] - 0.004, u0[2] + 0.010, 1 - u)
    side = beside_edge(ps)
    wide = np.linalg.norm(np.diff(ps, axis=1), axis=2).sum(1, keepdims=True) / p.mx
    us = u[None] * np.ones_like(rs)
    f = top_cloth.drape(p, us, 1 - rs, 0.24, 0.0024, 0.0029, wide)
    f = f * (0.25 + 0.75 * ss(0.010, 0.030, ds)) * ss(0, 0.012, side)
    edge = top_cloth.lip(side, 0.0036, 0.0006, 0.0006) + 0.0005 * np.exp(-(((side - 0.0008) / 0.0010) ** 2))
    x = ps + n * (f + np.maximum(top_cloth.trimmed(ds, 1) * on, edge))[..., None]
    y = top_cloth.Sheet(
        ps=x,
        th=0.0020,
        out=-1,
        uv=np.stack([us, 1 - rs], -1),
        rows=[*range(0, 17, 2), 22, 30, len(rs) - 1],
        cols=3,
        r=4,
        fat=1.1,
        ns=n,
    )
    _ = (
        Mesh()
        .add(y.verts, y.faces, y.carried(wbody(ps.reshape(-1, 3))), y.uvs, y.mats)
        .out(ctx, "top_bib", [cloth_, m.ivory_in], outline=0.0016, line=SEAM, sharp=75, fine=0)
    )
    return Chest.over(x.reshape(-1, 3))

def beside_edge(ps: F64) -> F64:
    """distance of every point of a grid to the first or last point of its row"""
    return np.minimum(np.linalg.norm(ps - ps[:, :1], axis=2), np.linalg.norm(ps - ps[:, -1:], axis=2))

def ruffled(
    ctx: Ctx,
    name: str,
    mats: list[bpy.types.Material],
    ws: Skin,
    strip: top_cloth.Flounce,
    out: int,
    outline: float = 0.0015,
    closed: bool = False,
) -> None:
    """a strip from top_cloth.flounce as cloth: turned-up hem, round edge, the uv of the tiling ruffle texture; mats:
    outer cloth and lining"""
    p, ns = top_cloth.hemmed(strip, out, closed)
    ph, qs = strip.phase, strip.rows
    u = np.append(ph, ph[0] + round(ph[-1] - ph[0] + ph[1] - ph[0])) if closed else ph
    n = len(qs)
    x = top_cloth.Sheet(
        ps=p,
        th=0.0010 * (0.6 + 0.4 * ss(0, 0.15, qs) + 0.35 * ss(0.86, 0.90, qs))[:, None],
        out=out,
        closed=closed,
        uv=np.stack(np.meshgrid(u / 4, 1 - qs), -1),
        rows=[*range(0, n - 8, 2), n - 7, n - 4, n - 1],
        cols=2,
        r=3,
        fat=1.15,
        top=1,
        ns=ns,
    )
    _ = (
        Mesh()
        .add(x.verts, x.faces, ws(x.verts), x.uvs, x.mats)
        .out(ctx, name, mats, outline=outline, sharp=75, line=SEAM, fine=0)
    )

class Layer(NamedTuple):
    """one layer of the jabot: its seam seen from the front (x, z), metres over the blouse at the seam and at the hem,
    length in the middle, at .55 and at the ends, seed, depth, growth and drop of its folds"""

    seam: Points
    off: tuple[float, float]
    length: tuple[float, float, float]
    seed: int
    depth: float
    rise: tuple[float, float]
    drop: float

JABOT: Final[tuple[Layer, ...]] = (
    Layer(  # over the ruffle
        seam=[(-0.0500, 1.3365), (-0.026, 1.3165), (0, 1.3065), (0.026, 1.3165), (0.0500, 1.3365)],
        off=(0.0046, 0.0068),
        length=(0.0365, 0.0330, 0.0150),
        seed=24,
        depth=0.0105,
        rise=(0.02, 1.15),
        drop=0.22,
    ),
    Layer(  # under it
        seam=[(-0.0365, 1.3050), (-0.019, 1.2940), (0, 1.2870), (0.019, 1.2940), (0.0365, 1.3050)],
        off=(0.0014, 0.0022),
        length=(0.0355, 0.0310, 0.0150),
        seed=33,
        depth=0.0125,
        rise=(0.02, 1.7),
        drop=0.13,
    ),
)

def jabot(ctx: Ctx, c: Chest, m: Cloths) -> None:
    """the ruffle round the bib and two layers that come out from under it. c: the blouse, on which they lie one over
    the other"""

    def lay(x: F64, z: F64) -> tuple[F64, F64, F64]:
        """a seam line on the blouse -> its points, normals and the direction across it, downwards"""
        ps, n = c.point(x, z)
        per = unit(np.cross(unit(np.gradient(ps, axis=0)), n))
        return ps, n, per * np.sign(-per[:, 2:3])

    def hang(x: F64, z: F64) -> tuple[F64, F64]:
        """the blouse as a floor: under the bust the cloth hangs straight down"""
        ps, n = c.point(x, np.maximum(z, 1.256))
        ps[:, 2] = np.minimum(ps[:, 2], z)
        return ps, n

    mats = [m.flute, m.ivory_in]
    h = resample(np.array([(x, 0, z) for x, z in HEM]), 240)
    x, z = h[:, 0], h[:, 2]
    ax = np.abs(x)
    # its seam lies under the bib, at the tips not as high: there the yoke begins
    p, n, per = lay(x, z + np.interp(ax, [0.055, 0.075], [0.0034, 0.0002]))
    strip = top_cloth.flounce(
        seam=p,
        down=per * 0.55 + np.array([0, 0, -1.0]) * 0.65,
        outward=n,
        # short and flat where the jabot lies on it
        length=np.interp(ax, [0, 0.036, 0.052, 0.08, 0.0985], [0.0130, 0.0140, 0.0225, 0.0205, 0.0150]),
        lam=0.0180,
        seed=12,
        floor=hang,
        # flat enough to slip under the corner of the yoke
        off=(np.interp(ax, [0.060, 0.078], [0.0022, 0.0]), 0.0022),
        depth=np.interp(ax, [0.046, 0.062], [0.0012, 0.0084]),
        rise=(0.0, 1.15),
        spw=34,
    )
    ruffled(ctx, "top_jab1", mats, wbody, strip, -1)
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

    for k, layer in enumerate(JABOT):
        h = resample(np.array([(x, 0, z) for x, z in layer.seam]), 160)
        x, z = h[:, 0], h[:, 2]
        ax = np.abs(x) / abs(layer.seam[0][0])
        p, n, per = lay(x, z)
        strip = top_cloth.flounce(
            seam=p,
            down=per * 0.22 + np.array([0, 0, -1.0]) + np.stack([np.sign(x) * ax * 0.30, 0 * x, 0 * x], -1),
            outward=n,
            length=PchipInterpolator([0, 0.55, 1], layer.length)(ax),
            lam=0.0165,
            seed=layer.seed,
            floor=hang,
            off=layer.off,
            depth=layer.depth,
            rise=layer.rise,
            drop=layer.drop,
            ends=0.45,
            spw=42,
        )
        ruffled(ctx, f"top_jab{k + 2}", mats, wj, strip, -1, outline=0.0016)

def armhole_frill(ctx: Ctx, b: Torso, tf: PchipInterpolator, ms: Cloths, cape: WornCape) -> None:
    """narrow gathered ruffle that lies on the cape along the edge of the yoke, from the arm pit to the shoulder: it is
    laid out flat and then put on the net of the cape"""
    x = Mesh()
    q = np.linspace(0.035, 0.335, 90)
    p, _n = cape.net.at(q, cape.seam(q))
    ls = lengths(p)
    long = np.interp(ls / float(ls[-1]), [0, 0.10, 0.55, 0.85, 1], [0.0118, 0.0172, 0.0168, 0.0136, 0.0082])
    v = np.array([0, 0.10, 0.20, 0.30, 0.34, 0.38, 0.44, 0.50, 0.60, 0.70, 0.79, 0.86, 0.905, 0.95, 1])
    up = np.interp(v, [0, 0.30, 0.34, 0.79, 0.86, 1], [0.0005, 0.0005, 0, 0, 0.00025, 0.00025])
    for m, sd in ((False, 61), (True, 62)):
        r, ph = gathers(
            seam=np.stack([ls, 0 * ls, 0 * ls], 1),
            down=np.array([[0.0, 1, 0]] * 90),
            out=np.array([[0.0, 0, 1]] * 90),
            length=long,
            n=18,
            seed=sd,
            depth=0.0033,
            v=v,
            om=(48, 78),
            om0=20,
            spw=14,
            seat=0.0,
            vary=0.45,
            lvar=0.08,
            drop=0.05,
            nip=0.0,
            sway=0.16,
            bow=0.8,
        )
        h = r[..., 2] * ss(0.28, 0.52, v)[:, None] + np.interp(v, [0, 0.20, 0.5], [0.0021, 0.0017, 0.0013])[:, None]
        a = np.interp(r[..., 0], ls, q)
        g = cape.net.at(a, cape.seam(a) + (0.0030 - r[..., 1]) / 0.20, h.ravel())[0].reshape(r.shape)
        # the seam sits in the thickness of the edge of the yoke
        th = cape.form.th(a)
        s = b.off(th, tf(th), 0.0040) + cape.form.d0(a) * (r[..., 1:2] - 0.0030)
        g = s + (g - s) * ss(0.22, 0.50, v)[:, None, None]
        uv = np.stack(np.meshgrid(ph / 4, 1 - v), -1)
        c = cloth(g, 0.0006, -1, uv=uv, up=up[:, None], ring=(50, 130))
        _ = x.add(c.v, c.f, wbody(c.v), c.u, c.lining, mirror=m)
    _ = x.out(ctx, "top_armfrill", [ms.flute, ms.ivory_in], outline=0.0011, line=SEAM, fine=0)

BONE: Final[tuple[int, ...]] = (24, 46, 68, 92, 118)  # degrees of the seams, a bone in a stitched channel on each
CHANNELS: Final[tuple[int, ...]] = (BONE[0], *BONE[2:])  # on the second seam the front lies over the side instead
RADIUS: Final[float] = 0.080  # the picture of the corset: metres of canvas per radian
TALL: Final[float] = 0.074  # and its height
MM: Final[float] = float(np.degrees(0.001 / RADIUS))  # degrees of a millimetre on it
CLOSED: Final[float] = 4.6  # degrees from the middle of the back to the edge of the laced strip
FRONT: Final[float] = BONE[1] + 3.6 * MM  # degrees where the front ends
# the painted seams bow a little towards the front in the middle of their height: degrees, share of the height
BOW: Final[F64] = stitch.smooth(np.array([(0, -0.02), (-0.9, 0.5), (0, 1.02)]), 20)

def bowed(g: F64, v: F64) -> F64:
    """how far the seams at g degrees from the front are bowed at the share v of the height"""
    return np.interp(v, BOW[:, 1], BOW[:, 0]) * (ss(6, 20, g) * (1 - ss(122, 145, g)))

@final
class Waist:
    """the finished surface of the corset: panels with bones in stitched channels, the front as a layer over the sides,
    the laced strip at the back"""

    def __init__(self, p: top_tex.Paint) -> None:
        self.paint: top_tex.Paint = p

    def relief(self, a: F64, v: F64) -> F64:
        """height over the plain form; a signed degrees from the front, v 0 upper .. 1 lower edge"""
        g = np.abs(a)
        g = g - bowed(g, v)
        h = 0.00065 * (1 - ss(FRONT - 0.7 * MM, FRONT + 0.7 * MM, g))
        q = (g - FRONT) / MM
        h = h - 0.00028 * np.exp(-(((q + 1.2) / 0.6) ** 2)) - 0.00025 * np.exp(-(((q - 1.0) / 0.8) ** 2))
        for b in CHANNELS:
            q = np.abs(g - b) / MM
            h = h + 0.00060 * (1 - ss(2.9, 4.5, q)) + 0.00055 * np.sqrt(np.clip(1 - (q / 2.6) ** 2, 0, 1))
            h = h - 0.00022 * np.exp(-(((q - 2.7) / 0.4) ** 2)) - 0.00018 * np.exp(-(((q - 4.9) / 0.9) ** 2))
        q = (180 - g) / MM
        e = CLOSED / MM
        h = h + 0.0006 * (1 - ss(e - 0.5, e + 0.5, q)) - 0.00045 * np.exp(-((q / 0.6) ** 2))
        h = h - 0.00025 * np.exp(-(((q - e - 2.8) / 0.6) ** 2))
        d = np.minimum(v, 1 - v) * TALL
        h = h * ss(0.0012, 0.0062, d)
        level = top_cloth.drape(
            p=self.paint, u=(a / 360 + 0.5) % 1.0, v=1 - v, gain=0.17, tall=0.0009, narrow=0.0029, least=0.0052
        )
        return h + level * ss(0.004, 0.014, d)

    def point(self, th: float | F64, z: float | F64, o: float | F64 = 0.0) -> F64:
        """o metres above it"""
        a = (np.asarray(th, float) + math.pi) % TAU - math.pi
        v = np.clip((ztop(a) - z) / (ztop(a) - zbot(a)), 0, 1)
        return corset_point(a, z, self.relief(np.degrees(a), v) + o)

def fill(x: F64, gap: float) -> F64:
    """sorted places x with more of them where two are further apart than gap"""
    x = np.unique(np.round(x, 5))
    parts: list[F64] = [np.linspace(a, b, math.ceil((b - a) / gap) + 1)[:-1] for a, b in pairwise(x)]
    return np.concatenate([*parts, x[-1:]])

def corset(ctx: Ctx, m: Cloths) -> Waist:
    """Returns its finished surface"""
    cloth_, p = top_paint.corset(RADIUS, TALL, BONE)
    waist = Waist(p)

    def about(b: float, at: Sequence[float]) -> F64:
        """places at millimetres beside b degrees"""
        return b + np.array(at) * MM

    rib = (-5.4, -4.5, -4.1, -3.6, -3.1, -2.6, -2.2, -1.2, 0, 1.2, 2.2, 2.6, 3.1, 3.6, 4.1, 4.5, 5.4)
    # columns: close together where there is something to see
    g = fill(
        x=np.concatenate(
            [
                np.array([0, 0.8, 1.6, 2.4, 3.4, 5.0]),
                *(about(b, rib) for b in CHANNELS),
                about(FRONT, (-2.6, -1.8, -1.2, -0.6, -0.25, 0.25, 0.6, 1.0, 1.7, 2.6)),
                180 - about(CLOSED, (4.0, 3.2, 2.8, 2.4, 1.4, 0.5, 0.2, -0.2, -0.5, -1.2)),
                180 - about(0, (0, 0.5, 1.1, 1.9)),
            ]
        ),
        gap=2.3,
    )
    v = np.array([0, 0.02, 0.05, *np.linspace(0.085, 0.915, 27), 0.95, 0.98, 1.0])
    gs, v_ = np.meshgrid(np.concatenate([g, -g[-2:0:-1]]), v)
    gs = gs + np.sign(gs) * bowed(np.abs(gs), v_)
    ths = np.radians(gs)
    zs = ztop(ths) + (zbot(ths) - ztop(ths)) * v_
    base = corset_point(ths, zs, 0.0)
    ps = corset_point(ths, zs, waist.relief(gs, v_))
    gs = np.concatenate([gs, gs[:, :1]], 1)
    gs[:, len(g) :] += 360
    x = top_cloth.Sheet(
        ps=ps,
        th=0.0030,
        out=-1,
        closed=True,
        uv=np.stack([gs / 360 + 0.5, 1 - np.concatenate([v_, v_[:, :1]], 1)], -1),
        rows=[*range(0, 33, 6), 32],
        cols=3,
        r=1,
        fat=0.3,
        ns=gnorm(base, True) * -1,
    )
    y = Mesh().add(x.verts, x.faces, x.carried(wbody(base.reshape(-1, 3))), x.uvs, x.mats)
    lace(y, waist)
    _ = y.out(ctx, "top_corset", [cloth_, m.black_in], outline=0.0032, sharp=75, fine=0)
    # binding: a round roll over both edges; its section stays upright, so that the peak at the front has a clean mitre
    half = fill(np.array([*np.arange(0, 6.1, 0.45), 8, 12, 180]), 2.6)
    a = np.radians(np.concatenate([half, -half[-2:0:-1]]))
    es = Mesh()
    for z, d in ((ztop(a), -1), (zbot(a), 1)):
        o = corset_point(a, z + d * 0.0014, -0.0007)
        n = corset_point(a, z + d * 0.0014, 0.01) - corset_point(a, z + d * 0.0014, 0.0)
        n[:, 2] = 0
        n = unit(n)
        up = np.broadcast_to(np.array([0, 0, 1.0]), n.shape)
        vs, fs, us = tube(o, ngon(16), 0.0026, 0.0032, closed=True, frame=(up, n))
        _ = es.add(vs, [f[::-1] for f in fs] if np.cross(up[0], n[0])[0] > 0 else fs, wbody(vs), us)
    _ = es.out(ctx, "top_corset_bind", m.bind, outline=0.0016, fine=0)
    return waist

def lace(x: Mesh, waist: Waist) -> None:
    """the lacing at the back, laid exactly over the painted one: silk cords through eyelets"""

    def z(t: float | F64, v: float | F64) -> F64:
        return ztop(t) + (zbot(t) - ztop(t)) * v

    def put(vs: F64, fs: Sequence[Sequence[int]], own: F64, d: F64, v: F64) -> None:
        """uv = the place on the picture below every vertex; own: rounds of the section"""
        at = np.concatenate([np.array(f) for f in fs])
        _ = x.add(vs, fs, wbody(np.repeat(own, len(vs) // len(own), 0)), np.stack([d, 1 - v], 1)[at])

    for j in range(9):
        v0 = 0.075 + 0.105 * j
        for sg in (1, -1):
            t = np.linspace(0, 1, 9)
            d, v = sg * 2.9 * (2 * t - 1), v0 + 0.080 * t
            a = math.pi + np.radians(d)
            # one lies over the other, both dive into their eyelets
            o = 0.0004 + 0.0011 * (sg > 0) * np.exp(-(((t - 0.5) / 0.22) ** 2)) - 0.0009 * np.abs(2 * t - 1) ** 6
            ps = waist.point(a, z(a, v), o)
            vs, fs, _us = tube(ps, ngon(6), 0.00078, up=(0, 1, 0))
            put(vs, fs, ps, np.repeat(d, 6) / 360 + 1.0, np.repeat(v, 6))
        for sg in (1, -1):
            a = math.pi + float(np.radians(sg * 3.2))
            c = waist.point(a, z(a, v0), 0.0002)
            n = waist.point(a, z(a, v0), 0.01) - c
            vs, fs, _us = ringlet(c, n, 0.00135, 0.00045, 12, 5)
            q = vs - c
            put(vs, fs, c[None], 1.0 + sg * 3.2 / 360 - 0.8 * q[:, 0] / (TAU * 0.080), v0 - 0.8 * q[:, 2] / TALL)

def collar(ctx: Ctx, m: Cloths) -> None:
    """gathered stand and the ruffle on it"""
    nu = 264
    th = np.linspace(0, TAU, nu, endpoint=False)

    def ring(th: F64, a: float, yf: float, yb: float, zf: float, zs: float, zb: float) -> F64:
        c, s_ = np.cos(th), np.sin(th)
        w = np.abs(c) ** 2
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
    rows = np.array([0, 0.05, 0.10, 0.15, 0.19, 0.24, *np.linspace(0.31, 0.68, 6), 0.76, 0.82, 0.88, 0.94, 1.0])
    cloth_, p = top_paint.band()
    ps = np.stack([ring(th, *cs(v)) for v in rows])
    ns = gnorm(ps, True)
    vs = np.broadcast_to(rows[:, None], ps.shape[:2])
    # the painted gathers, drawn in once more by the two rows of stitches
    f = 1.25 * top_cloth.drape(p, th / TAU, vs, 0.36, 0.0011)
    f = f - 0.0005 * (np.exp(-(((vs - 0.80) / 0.035) ** 2)) + np.exp(-(((vs - 0.18) / 0.035) ** 2)))
    x = top_cloth.Sheet(
        ps=ps + ns * f[..., None],
        th=0.0016,
        out=1,
        closed=True,
        uv=np.stack(np.meshgrid(np.arange(nu + 1) / nu, rows), -1),
        rows=[0, 5, 11, len(rows) - 1],
        cols=4,
        r=2,
        ns=ns,
    )
    _ = (
        Mesh()
        .add(x.verts, x.faces, wneck(x.verts), x.uvs, x.mats)
        .out(ctx, "top_collar", [cloth_, m.ivory_in], outline=0.0020, line=WL, sharp=75, fine=0)
    )
    th = np.linspace(0, TAU, 201)
    n = np.stack([np.sin(th), -np.cos(th), 0 * th], -1)
    # shorter in front, under the chin
    dip = np.exp(-(((th + math.pi) % TAU - math.pi) ** 2) / rad(13) ** 2)
    strip = top_cloth.flounce(
        seam=ring(th, *cs(0.985)),
        down=np.array([0, 0.05, 1.0]) + 0.34 * n,
        outward=n,
        length=0.0150 + 0.0012 * np.cos(th * 3) - 0.0050 * dip,
        lam=0.0158,
        seed=8,
        om=(72, 98),
        om0=52,
        depth=0.0098,
        rise=(0.16, 0.85),
        drop=0.26,
        vary=0.32,
        jit=0.34,
        spw=34,
        closed=True,
    )
    ruffled(ctx, "top_collar_frill", [m.frill, m.ivory_in], wneck, strip, 1, outline=0.0014, closed=True)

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

# fitted lower sleeve
LO: Final[Tube] = Tube(
    np.array(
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
)

# the foot of the balloon: the cloth stands up out of the band, falls over and hangs in a full round over it. Place on
# the sleeve as cut -> distance from the lower sleeve and height over its upper edge, metres
BAG: Final[F64] = np.array(
    [
        (0.850, 0.0285, 0.0348),
        (0.867, 0.0268, 0.0296),
        (0.884, 0.0241, 0.0247),
        (0.900, 0.0203, 0.0211),
        (0.915, 0.0161, 0.0181),
        (0.929, 0.0118, 0.0158),
        (0.940, 0.0078, 0.0140),
        (0.950, 0.0042, 0.0125),
        (0.959, 0.0018, 0.0101),
        (0.969, 0.0010, 0.0066),
        (0.982, 0.0009, 0.0020),
        (1.0, 0.0009, -0.0045),
    ]
)

def pleats(f: Folds, seed: int, per: float, u: F64, t: F64) -> F64:
    """gathers of the balloon over the band, -1..0: round closed folds side by side with soft valleys between them.
    These lie where the loops of f are drawn and once more between them; each runs up the sleeve as far as it
    likes. u, t: grids"""
    rng = np.random.default_rng(seed)
    drawn = np.sort([g.u % per for g in f.it if g.big < 2])
    drawn = drawn[np.append(True, np.diff(drawn) > per / 40)]
    q: list[float] = []
    for a, c in zip(drawn, np.append(drawn[1:], drawn[0] + per)):
        n = max(1, round((c - a) / (per / 21)))
        q += [a + (c - a) * (k + (0.14 * rng.uniform(-1, 1) if k else 0)) / n for k in range(n)]
    b = np.array([*q, q[0] + per])
    n = len(q)
    x = (u - q[0]) % per + q[0]
    k = np.clip(np.searchsorted(b, x, "right") - 1, 0, n - 1)
    z = 2 * (x - b[k]) / (b[k + 1] - b[k]) - 1
    top = rng.uniform(0.74, 0.86, n)
    return (np.cos(z * math.pi / 2) ** 1.25 - 1) * ss(0, 1, (t - top[k]) / (0.915 - top[k]))

def hanging_folds(sd: int, h: float, per: float) -> list[Crease]:
    """long soft folds that climb from the hanging foot of the balloon"""
    rng = np.random.default_rng(sd + 9)
    folds: list[Crease] = []
    for i in range(6):
        u = per * (i + 0.5 + 0.3 * rng.uniform(-1, 1)) / 6
        a, b, k = h * rng.uniform(0.90, 0.94), h * rng.uniform(0.44, 0.66), rng.uniform(-0.012, 0.012)
        folds.append(
            Crease(
                path=[(u, a), (u + 0.25 * k, a + 0.35 * (b - a)), (u + 0.7 * k, a + 0.7 * (b - a)), (u + k, b)],
                w=rng.uniform(0.0095, 0.0135),
                side=int(rng.choice([-1, 1])),
                amp=rng.uniform(0.6, 0.95),
                grow=0.7,
                die=0.8,
                start=0.10,
            )
        )
    return folds

def puff(ctx: Ctx, side: str, sd: int, mir: bool, u_: Under) -> None:
    """the balloon"""
    nu = 220
    ph = np.linspace(0, TAU, nu, endpoint=False)
    t = np.concatenate(
        [
            np.linspace(0, 0.40, 9)[:-1],
            np.linspace(0.40, 0.80, 25)[:-1],
            np.linspace(0.80, 0.90, 11)[:-1],
            np.linspace(0.90, 1, 29),
        ]
    )
    phs, tt = np.meshgrid(ph, t)
    fs = puff_folds(sd)
    cloth_, p = top_paint.puff(fs, sd, side, UP.length)
    r = PchipInterpolator(BAG[:, 0], BAG[:, 1])(np.clip(tt, 0.85, 1))
    a = PchipInterpolator(BAG[:, 0], BAG[:, 2])(np.clip(tt, 0.85, 1))
    # the weight of the cloth: it hangs lowest outside and behind the arm
    a = a - 0.0015 * (0.5 + 0.5 * np.cos(phs - rad(120))) * ss(0.008, 0.030, r) * ss(0.80, 0.88, tt)
    k = ss(0.80, 0.885, tt)
    z = (LO.cs(0) - UP.cs(tt)) @ unit(UP.cs(1.0, 1))
    ps = UP.point(phs, tt, (r + 0.0315 - UP.sp(tt)[..., 3]) * k) - unit(UP.cs(1.0, 1)) * ((a - z) * k)[..., None]
    # at the band the foot follows the forearm, not the upper arm
    foot = LO.point(phs, 0, r) - unit(LO.cs(0, 1)) * a[..., None]
    ps = ps + (foot - ps) * ss(0.83, 0.92, tt)[..., None]
    ns = -gnorm(ps, True)
    # the loops over the band are drawn with two lines each
    lines: dict[int, list[float]] = {2: [0.42], 1: [0.52, 0.28], 0: [0.48]}
    drawn = [0.50] * 7  # long folds that sweep down the balloon
    for f in fs.it:
        drawn += lines[f.big]
    x, y = phs * 0.055, tt * UP.length
    per = TAU * 0.055
    g = relief(
        p=p,
        x=x,
        y=y,
        depth=lambda n, fold: (drawn[n] if n < len(drawn) else 0.34) * fold.w,
        per=per,
        wmin=0.0056,
    )
    for fold in hanging_folds(sd, UP.length, per):
        g = g + 0.36 * fold.w * crease(p, fold, x.ravel(), y.ravel(), per, 0.0050).reshape(g.shape)
    back = 0.72 + 0.38 * (0.5 + 0.5 * np.cos(phs - rad(135)))
    g = g * back * (1 - ss(0.86, 0.93, tt)) * (0.15 + 0.85 * ss(0.20, 0.46, tt))
    deep = np.interp(tt, [0.86, 0.90, 0.93, 0.95, 0.97], [0.0021, 0.0017, 0.0009, 0.0004, 0])
    g = g + pleats(fs, sd + 9, per, x, tt) * deep
    g = g + 0.0022 * np.sin(2 * phs + 5.2 * tt + sd) * np.sin(math.pi * tt) * (1 - k)
    ps = ps + ns * g[..., None]
    t0 = np.concatenate([np.linspace(0, 0.60, 14)[:-1], np.linspace(0.60, 0.78, 8)[:-1], np.linspace(0.78, 1, 19)])
    ph0 = np.linspace(0, TAU, 112, endpoint=False)
    before = Before("top_puff" + side, t0, ph0, phs.ravel(), tt.ravel(), True)
    # room under the cape: found on the plain sleeve, so that no fold is pushed over its neighbour
    plain = UP.point(*np.meshgrid(ph0, t0))
    drawn_in = u_.draw_in(plain, lambda q, t: room(q, t) + 0.0015, blur=(1.4, 3.0)) - plain
    ps = ps + before(drawn_in.reshape(-1, 3)).reshape(ps.shape)
    v = ps.reshape(-1, 3)
    # a raised arm fills the sleeve: its upper half takes the shape that was fitted to the old net
    upper = (1 - ss(0.40, 0.62, tt.ravel()))[:, None]
    raise_psd.MAP["top_puff" + side] = (
        before,
        (before(before.old) - v * np.array([-1 if mir else 1, 1, 1])) * upper,
    )
    fc, ic = sheet_faces(len(t), nu, True, True)
    uv = np.stack(np.meshgrid(np.arange(nu + 1) / nu, 1 - t), -1)
    us = np.concatenate([uv[ic[..., 0], ic[..., 1]].reshape(-1, 2), np.zeros((nu, 2))])
    _ = (
        Mesh()
        .add(v, [*fc.tolist(), list(range(nu))], warm(v), us, mirror=mir)
        .out(ctx, "top_puff" + side, cloth_, outline=0.0032, line=WL, fine=0)
    )

LACE: Final[float] = rad(66)
# eyelets: rows down the sleeve (the first one lies under the band), distance from the middle of the slit
ROWS: Final[F64] = np.array([0.050, 0.172, 0.274, 0.375, 0.475])
HOLE: Final[F64] = np.interp([0.075, 0.175, 0.275, 0.375, 0.475], [0.05, 0.5], [0.0185, 0.0120])

def slit(t: F64) -> F64:
    """half width of the opening under the lacing, as it is painted; the cloth is pulled in at every eyelet"""
    e = np.linspace(-0.05, 0.05, 11)[:, None]  # no corner where the painted lines bend
    w = np.interp(t + e, [0, 0.10, 0.50, 0.60], [HOLE[0] * 0.62, HOLE[0] * 0.60, HOLE[-1] * 0.52, 0.0006]).mean(0)
    pull = np.zeros_like(t)
    for r in ROWS:
        pull = pull + np.exp(-(((t - r) / 0.034) ** 2))
    return w + 0.0004 * (0.5 - pull) * ss(0.58, 0.44, t)

def lower_folds(sd: int) -> Folds:
    rng = np.random.default_rng(sd + 1)
    it: list[Groove] = []
    # from the band down, then from the cuff up: end held, free end, width, depth, slant, how many
    for v1, lo, hi, w, d0, d1, sl, n in (
        (0.0, 0.30, 0.45, 0.0040, 0.0012, 0.0022, 0.08, 5),
        (1.0, 0.55, 0.75, 0.0036, 0.0014, 0.0026, 0.06, 6),
    ):
        for _k in range(n):
            it.append(
                Groove(
                    u=rng.uniform(0, TAU * 0.03),
                    w=w,
                    d=rng.uniform(d0, d1),
                    v0=rng.uniform(lo, hi),
                    v1=v1,
                    sl=rng.uniform(-sl, sl),
                )
            )
    return Folds(it, TAU * 0.03)

# the two gold cords above the cuff, seen from the end of the sleeve
CUFF_CORDS: Final[tuple[EdgeCord, EdgeCord]] = (EdgeCord(0.0126, 0.0012), EdgeCord(0.0083, 0.0022))

@final
class LowerSleeve:
    """the finished surface of the fitted sleeve"""

    def __init__(self, p: top_tex.Paint) -> None:
        self.paint: top_tex.Paint = p
        self.per: float = TAU * 0.030  # way round it
        self.middle: float = self.per * LACE / TAU  # where the slit is on it

    def folds(self, x: F64, t: F64) -> F64:
        """folds of the cloth alone, without the slit; x metres round, t 0..1 down"""
        h = LO.length
        # all of them wide and low: a short or narrow fold reads as a nick of the net in the outline
        k = [0.24] * 11 + [0.14] * 4 + [0] * 25  # gathers, bend folds, slit, seam and tucks
        g = relief(self.paint, x, t * h, lambda n, fold: fold.w * k[n], self.per, 0.0150)
        for v, a, c, s, am in (
            (0.22, 0.090, 0.024, 1, 1.0),
            (0.34, -0.026, -0.090, -1, 0.9),
            (0.74, -0.082, -0.018, 1, 0.9),
            (0.68, 0.084, 0.022, -1, 0.8),
        ):
            m = self.middle
            fold = Crease(
                path=[(m + a, v * h), (m + (a + c) / 2, (v + 0.026) * h), (m + c, (v + 0.004) * h)],
                w=0.0170,
                side=s,
                amp=am,
                grow=1.0,
                die=0.8,
                start=0.35,
            )
            g += 0.0011 * crease(self.paint, fold, x.ravel(), (t * h).ravel(), self.per, 0.0170).reshape(x.shape)
        q = np.abs((x - self.middle + self.per / 2) % self.per - self.per / 2)
        g = np.where(g < 0, g * ss(1.0, 0.955, t), g)  # nothing dips into the cuff
        return g * ss(0.004, 0.016, q - np.interp(t, [0, 0.5, 0.62, 0.86, 1], [0.017, 0.012, 0.006, 0.004, 0.000]))

    def at(self, x: float | F64, t: float | F64, o: float | F64 = 0.0) -> tuple[F64, F64]:
        """points o metres over the cloth, x metres beside the middle of the slit, and its normals; the slit itself is
        bridged"""
        x, t, o = np.broadcast_arrays(*(np.atleast_1d(np.asarray(k, float)) for k in (x, t, o)))
        c, e = x / 0.030 + LACE, 1e-3
        n = unit(-np.cross(LO.point(c + e, t) - LO.point(c - e, t), LO.point(c, t + e) - LO.point(c, t - e)))
        return LO.point(c, t) + n * (self.folds(x + self.middle, t) + o)[:, None], n

def lower(ctx: Ctx, m: Cloths, side: str, sd: int, mir: bool) -> LowerSleeve:
    """fitted sleeve: slit with turned edges under the lacing, felled seam along the back, folds where the arm bends and
    over the wrist, two gold cords on the turned end"""
    h = LO.length
    cloth_, p = top_paint.lower(lower_folds(sd), HOLE, h, LACE, sd, side)
    made = LowerSleeve(p)
    per, cx = made.per, made.middle
    ends = [0.0152, 0.0142, *cord(CUFF_CORDS[0]), *cord(CUFF_CORDS[1]), 0.0050, 0.0032, 0.0010, 0]
    t = np.concatenate([np.array([0, 0.012]), np.linspace(0.04, 0.885, 53), 1 - np.array(ends) / h])
    # columns follow the edges of the slit
    w = np.maximum(slit(t), 0.0014)[:, None]
    o = w + np.array([0.0001, 0.0006, 0.0016, 0.0030, 0.0042, 0.0047, 0.0064])
    far = o[:, -1:] + (per / 2 - o[:, -1:]) * np.linspace(0, 1, 60)[None, 1:]
    x = np.concatenate([w * np.array([0.32, 0.60]), w - 0.0005, o, far], 1)
    x = np.concatenate([0 * w, x, per - x[:, -2::-1]], 1)
    tt = np.broadcast_to(t[:, None], x.shape)
    ph = (x + cx) / 0.030
    s = np.where(x > per / 2, x - per, x)  # from the middle of the slit, + = to the back
    e = np.abs(s) - w
    y = tt * h
    g = made.folds(x + cx, tt)
    g = g - 0.0024 * ss(0.600, 0.575, tt) * ss(0.0001, -0.0005, e)
    up = 0.0010 * ss(0.635, 0.590, tt) * ss(-0.0004, 0.0006, e) * ss(0.0047, 0.0042, e)
    up = up * (1 - 0.30 * ridge(e, 0.0030, 0.002))
    sm = np.where(s > 0, per / 2 - s, -per / 2 - s)  # from the seam at the back
    sm = 0.0006 * ss(-0.0008, 0.0006, sm) * ss(0.0046, 0.0032, sm) - 0.0005 * np.exp(-(((sm + 0.0012) / 0.0011) ** 2))
    up = up + sm * ss(h - 0.0143, h - 0.0165, y)  # it ends under the turned end
    up = up + 0.00045 * ss(h - 0.0151, h - 0.0143, y) + beads(h - y, CUFF_CORDS)
    p0 = LO.point(ph, tt)
    ps = p0 + -gnorm(p0, True) * g[..., None]
    u = np.concatenate([ph, ph[:, :1] + TAU], 1) / TAU
    c = cloth(
        ps=ps,
        th=0.0018,
        out=-1,
        cu=True,
        uv=np.stack([u, np.broadcast_to(1 - t[:, None], u.shape)], -1),
        ns=-gnorm(ps, True),
        up=up,
    )
    _ = (
        Mesh()
        .add(c.v, c.f, warm(c.v), c.u, c.lining, c.rep(ink(h - y, CUFF_CORDS)), mirror=mir)
        .out(ctx, "top_lower" + side, [cloth_, m.ivory_in], outline=0.0028, line=WL, taper=True, fine=0)
    )
    return made

def band(ctx: Ctx, m: Cloths, side: str, mir: bool) -> None:
    """gathered band under the elbow: small tucks from both edges, held by three rows of stitches"""
    cloth_, p = top_paint.band()
    stitches = (0.0042, 0.0060, 0.0205)
    y = np.array(
        [
            *(0, 0.0009, 0.0021, 0.0033, 0.0042, 0.0051, 0.0060, 0.0072),
            *(0.0095, 0.0123, 0.0150, 0.0175, 0.0193, 0.0205, 0.0218, 0.0238, 0.0250),
        ]
    )
    nu = 256
    ph, ys = np.meshgrid(np.linspace(0, TAU, nu, endpoint=False), y)
    tt = ys / 0.025 * 0.135 - 0.02
    ax = unit(LO.cs(0, 1))
    o = 0.0036 - 0.0006 * ss(0.015, 0.025, ys) + 0.0008 * np.sin(math.pi * ys / 0.025)
    ps = LO.point(ph, np.clip(tt, 0, 1), o)
    ps = ps + ax * (np.minimum(tt, 0) * LO.length)[..., None]
    g = relief(p, ph / TAU * p.ux, ys, lambda _n, fold: 0.30 * fold.w, p.ux, 0.0021)
    held, dent = np.zeros_like(ys), np.zeros_like(ys)
    for a in stitches:
        held = held + ridge(ys, a, 0.0018)
        dent = dent + 0.00038 * ridge(ys, a, 0.0018)
    g = g * (1 - 0.55 * held)
    g = g - dent
    # both edges are turned and lie calm: the tucks begin below them
    g = g * ss(0.0010, 0.0036, ys) * ss(0.0245, 0.0222, ys) + 0.00035 * ss(0.0026, 0.0018, ys)
    c = cloth(
        ps=ps,
        th=0.0019,
        out=-1,
        cu=True,
        uv=np.stack(np.meshgrid(np.arange(nu + 1) / nu, 1 - y / 0.025), -1),
        ns=-gnorm(ps, True),
        up=g,
        c=4,
        ring=(50, 130),
    )
    _ = (
        Mesh()
        .add(c.v, c.f, warm(c.v), c.u, c.lining, mirror=mir)
        .out(ctx, "top_band" + side, [cloth_, m.ivory_in], outline=0.0020, line=WL, fine=0)
    )

class Around(NamedTuple):
    """closed line round the lower sleeve for a ruffle: angles, points, axis of the arm and outwards at every point"""

    angle: F64
    points: F64
    axis: F64
    out: F64

def around(t: float, o: float) -> Around:
    q = np.linspace(0, TAU, 181)
    a = LO.point(q, t, o)
    ax = np.broadcast_to(unit(LO.cs(t, 1)), a.shape)
    d = unit(LO.point(q, t, 0.02) - LO.point(q, t, 0))
    return Around(q, a, ax, unit(d - ax * (d * ax).sum(1)[:, None]))

def band_frill(ctx: Ctx, m: Cloths, side: str, sd: int, mir: bool) -> None:
    """small ruffle in the hollow under the balloon. Its foot runs flat and straight behind the edge of the band, the
    gathers open above it"""
    q, a, ax, o = around(0.0, 0.0023)
    ls = 0.0084
    rows = hem_rows(ls, 0.0009, 0.0022, 11)
    v = np.concatenate([np.zeros(2), rows.v])  # the first two rows go down into the band
    n = 17
    # towards the body the folds are seen end on: there they lie flatter, or they pile up to a lump
    k = np.abs((np.arange(n) + 0.5) / n * 360 - 245)
    r, ph = gathers(
        seam=a - ax * 0.0044,
        down=-ax,
        out=o,
        length=ls * (1 + 0.08 * np.sin(q - 0.3)),
        n=n,
        seed=sd + 2,
        depth=0.0024 * (1 - 0.75 * (0.5 + 0.5 * np.cos(math.pi * np.minimum(k / 120, 1)))),
        v=v,
        prof=lambda s: (0.95 * s - 0.09 * s * s, 0.20 * s + 0.30 * s * s),
        om=(54, 74),
        om0=26,
        spw=16,
        closed=True,
        seat=0.0,
        jit=0.24,
        vary=0.30,
        drop=0.10,
        lvar=0.07,
        skew=0.05,
        sway=0.05,
        nip=0.0,
        bow=0.9,
    )
    r[:2] += ax[0] * np.array([0.0036, 0.0016])[:, None, None]
    c = cloth(
        ps=r,
        th=0.0009,
        out=1,
        cu=True,
        uv=_strip_uv(ph, v),
        up=np.concatenate([np.zeros(2), 0.00025 * rows.hem + 0.0002 * rows.line])[:, None],
        ring=(45, 90, 135),
    )
    # stiffer cloth: every point is carried partly like the seam of its fold instead of its own place
    ws = warm(c.v + (c.rep(np.broadcast_to(r[:1], r.shape)) - c.v) * 0.3)
    _ = (
        Mesh()
        .add(c.v, c.f, ws, c.u, c.lining, mirror=mir)
        .out(ctx, "top_bandfrill" + side, [m.frill, m.ivory_in], outline=0.0015, line=SEAM, fine=0)
    )

def _strip_uv(ph: F64, v: F64) -> F64:
    """uv of a closed ruffle on the tiling ruffle texture"""
    return np.stack(np.meshgrid(np.append(ph, ph[-1] + ph[1] - ph[0]) / 4, 1 - v), -1)

def cuff(ctx: Ctx, m: Cloths, side: str, sd: int, mir: bool) -> None:
    """ruffle over the hand: gathered inside the end of the sleeve, open in round folds, turned hem with a row of
    stitches"""
    q, a, ax, o = around(1.0, 0.0)
    v, h, b = hem_rows(0.044, 0.0024, 0.0046, 16, 1.2)
    # it comes straight out of the sleeve and turns outwards round the edge
    s = np.array([0, 0.10, 0.17, 0.26, 0.42, 0.65, 1.0])
    outwards = PchipInterpolator(s, [0, 0.002, 0.022, 0.082, 0.205, 0.375, 0.610])
    along = PchipInterpolator(s, [0, 0.100, 0.168, 0.236, 0.350, 0.530, 0.800])
    r, ph = gathers(
        seam=a - ax * 0.0040 - o * 0.0031,
        down=ax,
        out=o,
        length=0.0440 - 0.0045 * np.cos(q),
        n=13,
        seed=sd + 3,
        depth=0.0112,
        v=v,
        prof=lambda s: (along(s), outwards(s)),
        om=(66, 104),
        om0=24,
        spw=24,
        closed=True,
        seat=0.04,
        vary=0.35,
        drop=0.10,
        lvar=0.07,
        nip=0.0010,
        nips=2,
        sway=0.22,
        bow=1.0,
        skew=0.20,
    )
    # beside the skirt (inner side of the arm, a little behind it) the ruffle hangs steeper and in shallower waves
    d: F64 = r - LO.cs(1)
    w: F64 = d - (d @ ax[0])[..., None] * ax[0]
    wide = np.linalg.norm(w, axis=2)
    e = np.maximum(wide - wide[:1], 0)
    to = LO.point(rad(275), 1, 0.02) - LO.point(rad(275), 1, 0)
    k = np.degrees(np.arccos(np.clip((unit(w) @ unit(to)), -1, 1)))
    k = 0.40 * (0.5 + 0.5 * np.cos(math.pi * np.minimum(k / 90, 1)))
    r = r - unit(w) * (e * k)[..., None] + ax[0] * (0.30 * e * k)[..., None]
    # full cloth: in less than 1.8 mm the shadow ray of toon.py (.8 mm steps through the ink) loses the ruffle and
    # flecks of light fall on the hand. The hem alone is thin
    th = np.interp(v, [0, 0.12, 0.80, 0.90, 1], [0.0014, 0.0018, 0.0018, 0.0014, 0.0013])
    c = cloth(
        ps=r,
        th=th[:, None],
        out=-1,
        cu=True,
        uv=_strip_uv(ph, v),
        up=(0.0004 * h + 0.00045 * b)[:, None],
        c=1,
        ring=(45, 90, 135),
    )
    _ = (
        Mesh()
        .add(c.v, c.f, warm(c.v), c.u, c.lining, mirror=mir)
        .out(ctx, "top_cuff" + side, [m.frill, m.ivory_in], outline=0.0020, line=WL, fine=0)
    )

def sleeve(ctx: Ctx, m: Cloths, side: str, u_: Under) -> None:
    mir = side == "R"
    sd = 40 + 7 * mir
    puff(ctx, side, sd, mir, u_)
    made = lower(ctx, m, side, sd, mir)
    band(ctx, m, side, mir)
    band_frill(ctx, m, side, sd, mir)
    cuff(ctx, m, side, sd, mir)
    lacing(ctx, m, made, side, mir)

def lacing(ctx: Ctx, m: Cloths, sleeve_: LowerSleeve, side: str, mir: bool) -> None:
    """criss-cross lace through the eyelets; its two ends run through a pair of rings, on which chain and charm hang"""
    at = sleeve_.at
    xs = Mesh()
    ys = Mesh()
    h = LO.length
    rr = 0.00165
    sides = 10

    def strand(x: F64, t: F64, o: F64, shade: Callable[[F64], F64]) -> None:
        g, k = np.linspace(0, 1, 25), np.linspace(0, 1, len(x))
        ps = resample(at(x, t, o)[0], 25)
        n = at(np.interp(g, k, x), np.interp(g, k, t))[1]
        t_ = unit(np.gradient(ps, axis=0))
        s = unit(np.cross(t_, n))
        r = rr * (0.55 + 0.45 * ss(0, 0.05, np.minimum(g, 1 - g)))
        vs, fs, us = tube(ps, ngon(sides), r, frame=(s, np.cross(s, t_)))
        us[:, 1] *= np.linalg.norm(np.diff(ps, axis=0), axis=1).sum() / 0.0066
        vs, fs, us = outward(vs, fs, us)
        _ = xs.add(vs, fs, warm(np.repeat(ps, sides, 0)), us, mirror=mir, dk=np.repeat(shade(g), sides))

    def ends(k: F64) -> F64:
        """it comes out of one eyelet and dives into the next"""
        return 0.85 * (1 - ss(0, 0.12, np.minimum(k, 1 - k)))

    k = np.array([0, 0.015, 0.05, 0.11, 0.20, 0.32, 0.42, 0.5])
    k = np.concatenate([k, 1 - k[-2::-1]])
    rise = np.interp(
        x=np.minimum(k, 1 - k),
        xp=[0, 0.015, 0.05, 0.11, 0.20, 0.32, 0.5],
        fp=[-0.0007, -0.0002, 0.0010, 0.0018, 0.0019, 0.0018, 0.0017],
    )
    for i in range(len(ROWS) - 1):
        for s_ in (1, -1):
            up = (s_ > 0) == (i % 2 == 0)
            over_ = (0.0021 if up else -0.0009) * np.exp(-(((k - 0.5) / 0.21) ** 2))
            t = ROWS[i] + (ROWS[i + 1] - ROWS[i]) * k
            # under the band the lace lies flat
            o = (rise + over_) * ss(0.112, 0.140, t) - 0.0010 * ss(0.140, 0.112, t)
            strand(-s_ * HOLE[i] + s_ * (HOLE[i] + HOLE[i + 1]) * k, t, o, ends)
    # the ends: through the ring, round its bar and back under it
    ring_t, bar = 0.588, 0.0038
    for s_ in (1, -1):
        x = s_ * np.array([HOLE[-1], HOLE[-1] - 0.0002, 0.0112, 0.0095, 0.0072, 0.0054, 0.0046, 0.0042, 0.0040])
        t = np.array([ROWS[-1], ROWS[-1] + 0.002, 0.484, 0.503, 0.530, 0.552, 0.564, 0.572, 0.574])
        o = np.array([-0.0007, -0.0002, 0.0012, 0.0019, 0.0024, 0.0040, 0.0038, 0.0018, -0.0006])
        strand(x, t, o, lambda k: 0.85 * (1 - ss(0, 0.12, k)))
    for r, c in zip(ROWS, HOLE):
        for s_ in (1, -1):
            p, n = at(s_ * c, r, 0.0005)
            v, f, u = outward(*ringlet(p[0], n[0], 0.0027, 0.0009, seg=20, sec=8))
            _ = ys.add(v, f, warm(np.repeat(p, len(v), 0)), u, mirror=mir)

    def ring(
        x: float, t: float, o: float, a: float, b: float, turn: float, lean: float = 0.0, r: float = 0.0009
    ) -> None:
        """link of the chain: a, b half length and half width, turn: about its length, lean: in the cloth"""
        ps, ns = at(x, t, o)
        c, n = ps[0], ns[0]
        d = unit(LO.cs(t, 1))
        d = unit(d - n * d.dot(n))
        s = np.cross(d, n)
        d, s = d * math.cos(lean) + s * math.sin(lean), s * math.cos(lean) - d * math.sin(lean)
        q = np.arange(20) * TAU / 20
        w = s * math.cos(turn) + n * math.sin(turn)
        # straight sides, round ends
        line = c + d * (np.cos(q) * a)[:, None] + w * (np.sign(np.sin(q)) * np.abs(np.sin(q)) ** 0.8 * b)[:, None]
        vs, fs, us = outward(*tube(line, ngon(8), r, up=n, closed=True))
        _ = ys.add(vs, fs, warm(vs), us, mirror=mir)

    for s_ in (1, -1):
        ring(s_ * 0.0026, ring_t, 0.0022, bar, 0.0027, 0.12 * s_, -0.42 * s_, 0.0011)
    y = ring_t * h + bar * math.cos(0.42) - 0.0020 + 0.0042
    for i in range(4):
        ring(0, y / h, 0.0024, 0.0042, 0.0025, 0.30 if i % 2 else 1.05)
        y += 0.0066
    y += -0.0066 + 0.0042 - 0.0018 + 0.0027
    ring(0, y / h, 0.0022, 0.0027, 0.0027, 1.05)
    p, n = at(0, (y + 0.0027 + 0.0056) / h, 0.0010)
    v, f, u, dk = sunbutton(p[0], n[0], 0.0064, 0.0032, nu=72)
    _ = ys.add(v, f, warm(v), u, mirror=mir, dk=dk)  # sun charm at the end of the chain
    _ = xs.out(ctx, "top_lace" + side, m.cord, outline=0.0011, fine=0)
    _ = ys.out(ctx, "top_eyelets" + side, m.gold, outline=0.0010, fine=0)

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
        self.th: PchipInterpolator = PchipInterpolator(k, a)
        q = np.linspace(0, 1, 64)
        c0 = b.off(self.th(q), tf(self.th(q)) - 0.028, 0.0008)
        self.center: CubicSpline = CubicSpline(q, c0)
        e = b.off(self.th(q), tf(self.th(q)), 0.0022)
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

# blouse: hardly any where it can be seen beside the cape; a little of it at the edges of the cape too, else a fold
# shows through
def room_blouse(q: F64, t: F64) -> F64:
    return np.maximum((0.003 + 0.006 * ss(0, 0.14, t)) * ss(0.04, 0.20, q) * ss(0.02, 0.13, 1 - q), 0.0026)

# sunbursts: s along the cape, metres above the hem, radius
MOTIF: Final[list[tuple[float, float, float]]] = [
    (0.246, 0.0565, 0.0285),
    (0.572, 0.0600, 0.0305),
    (0.848, 0.0590, 0.0280),
]

def clear_of(b: Torso, ps: F64, want: F64, blur: tuple[float, float] = (2.0, 3.0)) -> F64:
    """ps (rows, columns, 3) moved outwards until every point lies `want` metres over the torso as cut"""
    a, t = np.meshgrid(np.linspace(0.2, math.pi + 0.05, 260), np.linspace(0.08, 0.95, 260))
    s_, n = b.point(a, t).reshape(-1, 3), b.normal(a, t).reshape(-1, 3)
    tree = cKDTree(s_)
    q = ps.copy()
    for _k in range(3):
        d, i = tree.query(q.reshape(-1, 3))
        e = q.reshape(-1, 3) - s_[i]
        g = (e * n[i]).sum(1)
        lat = np.sqrt(np.maximum(d * d - g * g, 0))
        k = (np.maximum(want.ravel() - g, 0) * (1 - ss(0.004, 0.012, lat)) * (g > -0.02)).reshape(want.shape)
        soft = gaussian_filter1d(k, blur[0], axis=0, mode="nearest")
        k = np.maximum(gaussian_filter1d(soft, blur[1], axis=1, mode="nearest"), k)
        q = q + (n[i] * k.reshape(-1, 1)).reshape(ps.shape)
    return q

class CapeNet(NamedTuple):
    """the net of the cape: place along it (0..1) and t of every point, distance from the hem, relief of the turned hem
    with its cords, share of the ink line, and the outer surface"""

    q: F64
    t: F64
    d: F64
    h: F64
    line: F64
    net: Net

def cape_net(c: Cape, b: Torso, p: top_tex.Paint, distance: RegularGridInterpolator) -> CapeNet:
    """the cape as it is worn: gathers under the yoke run together into long folds of different length, the hem opens in
    flutes; all of them lie where the painting p has drawn them. distance(t, s) = distance from the hem that the
    painting was made with"""
    a = 0.00245 * np.array([0, 0.35, 0.95, 1.42, 1.72, 2.45])  # the turned edge at both ends
    qs = np.concatenate([a, np.linspace(float(a[-1]), 1 - float(a[-1]), 183)[1:-1], 1 - a[::-1]])
    tk = np.linspace(0, 1, 500)
    # the two gold cords, the upper one first
    trim = [EdgeCord(j.at, j.width) for j in top_paint.TRIM if j.kind == "cord"][::-1]
    d_ = np.array([0.0133, 0.0122, *cord(trim[0]), *cord(trim[1]), 0.0036, 0.0021, 0.0009, 0.0])
    s = np.concatenate([np.linspace(0, 0.11, 5)[:-1], np.linspace(0.11, 0.50, 20)[:-1], np.linspace(0.50, 1, 22)])
    t = np.empty((len(s) + len(d_), len(qs)))
    for i, a in enumerate(qs):
        way = -distance(np.stack([tk, np.full(len(tk), a)], 1))
        t[:, i] = np.concatenate([s * np.interp(-0.0158, way, tk), np.interp(-d_, way, tk)])
    q = np.broadcast_to(qs, t.shape)
    d = distance(np.stack([t, q], -1))
    ps = c.point(q, t)
    ns = -gnorm(ps)
    long = len(c.fd.it)  # so many long folds are drawn first, then nine flutes at the hem, then the gathers
    g = relief(
        p=p,
        x=q * p.ux * p.mx,
        y=(p.uy - d) * p.my,
        depth=lambda n, fold: fold.w * (0.72 if long <= n < long + 9 else 0.40),
        wmin=0.0062,
    )
    for sun in flowers(p):  # the embroidery holds the cloth flat
        r = np.hypot((q * p.ux - sun.c[0]) * p.mx, (p.uy - d - sun.c[1]) * p.my) / sun.r
        g = g * (0.25 + 0.75 * ss(0.80, 1.55, r))
    e = c.spread(qs)
    e = t[np.linalg.norm(ps - e[None], axis=2).argmin(0), np.arange(len(e))]  # the edge of the yoke
    waves = 0.0042 * np.cos(TAU * 4.5 * q + 0.6) + 0.0020 * np.cos(TAU * 8.3 * q + 1.9)
    g = g * ss(-0.02, 0.07, t - e) + waves * ss(0.25, 1, t) * (0.55 + 0.45 * np.abs(2 * q - 1))
    worn = clear_of(b, ps + ns * g[..., None], 0.0031 * ss(0.01, 0.07, t - e))
    h = ss(0.0131, 0.0123, d) * 0.00045 + ss(0.0030, 0.0010, d) * 0.0002
    h = np.maximum(h, 0.00035 * ss(0.0044, 0.0037, np.minimum(q, 1 - q) * p.ux * p.mx))
    h = h + beads(d, trim)
    ns = -gnorm(worn)
    return CapeNet(q, t, d, h, ink(d, trim), Net(worn + ns * h[..., None], ns, qs, d / 0.20))

def flowers(p: top_tex.Paint) -> list[top_tex.Flower]:
    return [op for op in p.ops if isinstance(op, top_tex.Flower)]

@final
class WornCape:
    """the finished left cape: its form, its net and the line on it where the edge of the yoke lies"""

    def __init__(self, form: Cape, net: Net) -> None:
        self.form: Cape = form
        self.net: Net = net
        k = np.linalg.norm(net.points - form.spread(net.u)[None], axis=2).argmin(0)
        self.edge: F64 = net.v[k, np.arange(len(k))]

    def seam(self, q: F64) -> F64:
        """texture coordinate v of the edge of the yoke at the place q along the cape"""
        return np.interp(q, self.net.u, self.edge)

class Part(NamedTuple):
    """a piece of the cape: vertices, faces, uv per loop, face material, place of every vertex along the cape and down
    it, share of the ink line"""

    v: F64
    f: list[list[int]]
    u: F64
    m: Ints
    q: F64
    t: F64
    line: F64

def capelet(ctx: Ctx, bs: Torso, tf: PchipInterpolator, ms: Cloths) -> WornCape:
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
    cloth_, p = top_paint.capelet(c.fd, g, q, t, MOTIF)
    distance = RegularGridInterpolator((t[:, 0], q[0]), np.linalg.norm(g - g[-1:], axis=2))
    q, t, d, h, line, net = cape_net(c, bs, p, distance)

    def carried(v: F64, q: F64, t: F64, m: int) -> Weights:
        """yoke at the seam, the chains of the cape below it: v rest position, q and t its place on the cape"""
        ws = {k: w * (1 - ss(0.02, 0.24, t)) for k, w in wbody(v).items()}
        x = q * (NC - 1)
        i = np.clip(np.floor(x).astype(int), 0, NC - 2)
        f = x - i
        f = f * f * (3 - 2 * f)
        r = ss(0.02, 0.24, t)
        for k in range(NC):
            w = np.where(i == k, 1 - f, 0) + np.where(i + 1 == k, f, 0)
            for b, ii, ww in ctx.chain_w(f"capelet#{k if m > 0 else 2 * NC - 1 - k:02d}", t):
                ws.setdefault(b, np.zeros(len(v)))[ii] += ww * w[ii] * r[ii]
        return ws

    # thin at its edges, 2.8 mm elsewhere: in thinner cloth the shadow ray of toon.py (.8 mm steps through the ink)
    # misses the cape and flecks of light fall on the sleeve
    th = 0.0018 + 0.0010 * ss(0.05, 0.16, np.minimum(q, 1 - q)) * ss(0.20, 0.35, t) * ss(0.0010, 0.0040, d)
    plain = net.points - net.normals * h[..., None]
    sheet = cloth(plain, th, -1, uv=np.stack([q, d / 0.20], -1), ns=net.normals, up=h)
    parts = [Part(sheet.v, sheet.f, sheet.u, sheet.lining, sheet.rep(q), sheet.rep(t), sheet.rep(line))]
    for sun in flowers(p):
        for pad in sunburst(net, p, sun):
            parts.append(
                Part(
                    v=pad.points,
                    f=pad.faces,
                    u=pad.uvs,
                    m=np.zeros(len(pad.faces), int),
                    q=pad.u,
                    t=net.lift(t, *net.grid(pad.u, pad.v)),
                    line=np.zeros(len(pad.points)),
                )
            )
    qs, tt = np.concatenate([x.q for x in parts]), np.concatenate([x.t for x in parts])
    base = c.point(qs, tt)
    worn = net.lift(plain, *net.grid(qs, distance(np.stack([tt, qs], -1)) / 0.20)) - base
    for m, sd in ((1, "L"), (-1, "R")):
        # over a raised arm the cloth is drawn smooth: a third of the folds is left
        mir = np.array([m, 1, 1])
        before = Before("top_capelet" + sd, ts, np.linspace(0, 1, 92), qs, tt)
        raise_psd.MAP["top_capelet" + sd] = (before, before(before.old) - base * mir - 0.67 * worn * mir)
        xs = Mesh()
        for x in parts:
            _ = xs.add(x.v, x.f, carried(x.v, x.q, x.t, m), x.u, x.m, x.line, mirror=m < 0)
        _ = xs.out(ctx, "top_capelet" + sd, [cloth_, ms.ivory_in], outline=0.0032, line=WL, taper=True, fine=0)
    return WornCape(c, net)

# ------------------------------------------------------------------ cravat and brooch
CRAVAT_Z: Final[F64] = np.array([1.4180, 1.3960, 1.3660, 1.3380, 1.3180, 1.3050, 1.2950])
# its front line in the side view
CRAVAT_Y: Final[CubicSpline] = CubicSpline(
    CRAVAT_Z[::-1], np.array([-0.0440, -0.0620, -0.0850, -0.1050, -0.1165, -0.1210, -0.1225])[::-1]
)
# its gold cords, seen from the hem and from the side edges
HEM_CORDS: Final[tuple[top_cloth.Couched, ...]] = (
    top_cloth.Couched(0.0060, 0.0020, 0.0009),
    top_cloth.Couched(0.0100, 0.0013, 0.0007),
)
SIDE_CORD: Final[tuple[top_cloth.Couched, ...]] = (top_cloth.Couched(0.0050, 0.0015, 0.0008),)

@overload
def half_width(v: float) -> float: ...
@overload
def half_width(v: F64) -> F64: ...
def half_width(v: float | F64) -> float | F64:
    """half width of the cravat, v 0 at the brooch .. 1 at the hem"""
    return 0.0100 + (0.0455 - 0.0100) * v**1.05

def cravat_form(u: F64, v: F64, pleat: F64, turn: float | F64 = 0.0) -> tuple[F64, F64]:
    """points and normals of the cravat; u -1..1 across, v 0..1 down; pleat depth of the middle fold, turn: the corners
    bend forward"""
    a = np.abs(u)
    zh = 1.3075 + 0.0205 * a - 0.0030 * np.sin(math.pi * np.clip(a, 0, 1))
    z = 1.4180 + (zh - 1.4180) * v
    ps = np.stack([u * half_width(v), CRAVAT_Y(z), z], -1)
    n = unit(np.stack([0 * z, -np.ones_like(z), CRAVAT_Y(z, 1)], -1))
    dep = (
        0.0062 * np.cos(np.clip((a - 0.50) / 0.50, -1, 1) * math.pi / 2) ** 1.15
        - pleat
        + 0.0016 * np.cos(a * math.pi * 3.1)
    ) * (0.40 + 0.70 * v)
    return ps + n * (dep + 0.0012 * np.sin(u * 8 + 1.2) * v + turn)[..., None], n

def cravat_columns(v: float) -> F64:
    """places -1..1 of the columns at the height v: they follow the gold line along both sides"""
    s = np.array([0, 0.0004, 0.0010, 0.0020, 0.0030, *top_cloth.across(SIDE_CORD), 0.0072])
    w = half_width(v)
    k = 1 - s * min(1, w / 0.014) / w
    k = np.concatenate([k[:-1], np.linspace(float(k[-1]), 0, 34)])
    return np.concatenate([-k, k[-2::-1]])

def cravat(ctx: Ctx, bib_: Chest, m: Cloths) -> None:
    """silk neckcloth: gathered under the brooch, two full pipes that open downwards, a deep soft pleat between them.
    bib_: what it lies on"""
    for k, x in enumerate((-1, 0, 1)):
        zz = np.linspace(1.4180, 1.3075 + 0.0205 * abs(x), 6)
        w = (1.4180 - zz) / (1.4180 - zz[-1])
        _ = ctx.chain(
            name=f"cravat#{k}",
            parent="chest",
            pts=np.stack([x * (0.0085 + 0.031 * w), CRAVAT_Y(zz) - 0.002, zz], 1),
            stiff=1.0,
            damp=0.12,
            grav=0.35,
            wind=0.75,
            radius=0.004,
            group="cravat",
            collide=False,
        )
    # the picture: distances from the hem on a plain net with the narrow crease the painter knew
    u0, v0 = np.linspace(-1, 1, 49), np.linspace(0, 1, 23)
    us, vs = np.meshgrid(u0, v0)
    ps, _n = cravat_form(us, vs, 0.0090 * np.exp(-((np.abs(us) / 0.075) ** 2)) * (1 - 0.92 * ss(0.58, 0.80, vs)))
    d = way_to(resample(ps[-1], 1500), ps)
    cloth_, p = top_paint.cravat(
        uu=np.linspace(0, 1, 49),
        vr=v0,
        d=d,
        w1=lambda v: 0.0100 + 0.0355 * v**1.05,
        al=lengths(ps[-1]),
    )
    # the cloth: rows that follow the gold lines above the hem
    d0 = np.array([0, 0.0004, 0.0010, 0.0020, 0.0032, *top_cloth.across(HEM_CORDS), 0.0125])
    ds = top_cloth.columns(d, u0, np.clip(cravat_columns(0.93), -1, 1 - 1e-9))
    lo, _k = top_cloth.isorows(ds, v0, d0[::-1])
    vs = np.concatenate([np.linspace(0, 1, 27)[:-1, None] * lo[:1], lo])
    tab = np.stack([cravat_columns(v) for v in np.linspace(0, 1, 101)])
    j = np.broadcast_to(np.arange(len(vs[0])), vs.shape)
    q = vs * 100
    i = np.clip(q.astype(int), 0, 99)
    us = tab[i, j] * (1 - (q - i)) + tab[i + 1, j] * (q - i)
    a = np.abs(us)
    w = half_width(vs)
    ds = RegularGridInterpolator((v0, u0), d)(np.stack([vs, us], -1))
    x = a * w / (0.0016 + 0.0086 * vs)
    pleat = 0.0092 * np.exp(-(x**2.6)) * ss(0.03, 0.30, vs) * (1 - 0.86 * ss(0.55, 0.98, vs))
    turn = 0.0062 * ss(0.62, 1, a) ** 1.5 * ss(0.62, 1, vs) ** 1.5
    turn = turn + 0.0022 * np.exp(-((a / 0.22) ** 2)) * ss(0.84, 1, vs)
    ps, nn = cravat_form(us, vs, pleat, turn)
    # the pipes roll a little over the pleat between them
    ps[..., 0] -= (
        np.sign(us) * 0.0022 * np.exp(-(((a - 0.27) / 0.12) ** 2)) * ss(0.10, 0.45, vs) * (1 - ss(0.75, 1, vs))
    )
    f = top_cloth.drape(
        p=p,
        u=(us + 1) / 2,
        v=1 - vs,
        gain=0.62,
        tall=0.0042,
        su=w / 0.045,
        pick=lambda o: abs(o.path[0][0] - 0.5) > 0.06,  # the middle pleat has its own form
    ) * ss(0, 0.14, vs)
    ps = ps + nn * (f * (0.35 + 0.65 * ss(0.004, 0.030, ds)))[..., None]
    lie, _n = bib_.point(ps[..., 0], ps[..., 2])
    gap = ps[..., 1] - np.where(np.isnan(lie[..., 1]), 1.0, lie[..., 1]) + 0.0026
    ps[..., 1] -= np.where(gap > -0.002, (gap + 0.002) ** 2 / 0.008 + np.maximum(gap - 0.002, 0) * 0.5, 0)
    ns = gnorm(ps) * -1
    s = (1 - a) * w
    h = top_cloth.bands(ds, HEM_CORDS[:1]) * ss(0.0036, 0.0052, s)
    h = np.maximum(h, top_cloth.bands(ds, HEM_CORDS[1:]) * ss(0.0080, 0.0100, s))
    h = np.maximum(h, top_cloth.bands(s, SIDE_CORD) * ss(0.02, 0.06, vs) * ss(0.0046, 0.0060, ds))
    rim = np.minimum(ds, s)
    h = h + top_cloth.lip(rim, 0.0030, 0.00030, 0.0006) + 0.0003 * np.exp(-(((rim - 0.0006) / 0.0008) ** 2))
    y = top_cloth.Sheet(
        ps=ps + ns * h[..., None],
        th=0.0014 * (0.4 + 0.6 * ss(0, 0.3, vs)),
        out=-1,
        uv=np.stack([us * 0.5 + 0.5, 1 - vs], -1),
        rows=[*range(0, 28, 3), 34, len(vs) - 1],
        cols=3,
        r=3,
        ns=ns,
    )
    q, vv = y.rep(us) + 1, y.rep(vs)
    i = np.clip(np.floor(q).astype(int), 0, 1)
    f = q - i
    r = ss(0.03, 0.30, vv)
    ws = {k: w * (1 - r) for k, w in y.carried(wbody(ps.reshape(-1, 3))).items()}
    for k in range(3):
        w = np.where(i == k, 1 - f, 0) + np.where(i + 1 == k, f, 0)
        for b, ii, ww in ctx.chain_w(f"cravat#{k}", vv):
            ws.setdefault(b, np.zeros(len(y.verts)))[ii] += ww * w[ii] * r[ii]
    _ = (
        Mesh()
        .add(y.verts, y.faces, ws, y.uvs, y.mats)
        .out(ctx, "top_cravat", [cloth_, m.black_in], outline=0.0028, sharp=75, fine=0)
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
def lerp(a: float | F64, b: float | F64, t: F64) -> F64:
    return a + (b - a) * t

def surf(th: float | F64, z: float | F64, o: float | F64, lay: float | F64 = 0.0) -> F64:
    """peplum layers: slip under the corset's lower edge, then follow the skirt. o metres above the skirt, lay the same
    up under the corset. The line of the waist is softened over 9 mm: it has corners"""
    th, z = np.broadcast_arrays(np.asarray(th, float), np.asarray(z, float))
    f = ss(1.1690, 1.1500, z)
    q = np.asarray(o) * f + (lay - 0.0012) * (1 - f)
    beside = np.zeros((*z.shape, 3))
    for w, e in ((0.22, 0.0022), (0.13, 0.0045)):
        for d in (e, -e):
            beside = beside + w * top_shape.waist_xyz(th, z + d, q)
    p = 0.30 * top_shape.waist_xyz(th, z, q) + beside
    p[..., 2] = z
    return p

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

# section of a gold cord that lies on the cloth, in half widths and heights
ROUND: Final[Points] = [
    (-1, -0.25),
    (-0.98, 0.25),
    (-0.80, 0.66),
    (-0.45, 0.92),
    (0, 1),
    (0.45, 0.92),
    (0.80, 0.66),
    (0.98, 0.25),
    (1, -0.25),
]

def pipe(x: Mesh, p: Path3, w: float | F64, h: float | F64, ws: Skin = wbody) -> None:
    v, f, u = tube(p.points, ROUND, np.asarray(w, float) / 2, h, frame=(p.sides, p.normals))
    u[:, 1] *= np.linalg.norm(np.diff(p.points, axis=0), axis=1).sum() / 0.0017
    _ = x.add(v, f, ws(v), u)  # uv counts the turns of the gold thread

class GoldLine(NamedTuple):
    """a gold cord on the peplum: its path, width and height"""

    path: Path3
    width: float
    height: float

@final
class Panel:
    """a finished piece of the peplum: its outer face for the test what lies under what, and the gold lines on it"""

    def __init__(self, ps: F64, ns: F64) -> None:
        self.lines: list[GoldLine] = []
        edge = cKDTree(np.concatenate([resample(q, 200) for q in (ps[0], ps[-1], ps[:, 0], ps[:, -1])]))
        points, normals = _denser(ps), unit(_denser(ns))
        k = edge.query(points)[0] > 0.0040
        self.points: F64 = points[k]
        self.normals: F64 = normals[k]
        self.tree: cKDTree = cKDTree(self.points)

    def covers(self, x: F64) -> Bools:
        """which of the points x lie under it, 2 to 4 mm inside its edge"""
        _d, i = self.tree.query(x)
        h = ((x - self.points[i]) * self.normals[i]).sum(1)
        flat = np.linalg.norm(x - self.points[i] - self.normals[i] * h[:, None], axis=1)
        return (h < 0.0004) & (h > -0.012) & (flat < 0.0024)

def _denser(q: F64) -> F64:
    """a grid with the middles between its rows and its columns, as a list of points"""
    q = np.concatenate([q, (q[1:] + q[:-1]) / 2]).swapaxes(0, 1)
    return np.concatenate([q, (q[1:] + q[:-1]) / 2]).reshape(-1, 3)

def gold(x: Mesh, panels: Sequence[Panel]) -> None:
    """the gold lines of the peplum: where another panel lies over them they end, a little way under it; an end that
    can be seen fades out into a point"""
    for a in panels:
        for p, w, h in a.lines:
            ls = arc_param(p.points)
            t = np.linspace(0, 1, max(12, int(np.linalg.norm(np.diff(p.points, axis=0), axis=1).sum() / 0.0021)))
            q = Path3(CubicSpline(ls, p.points)(t), PchipInterpolator(ls, p.normals)(t))
            free = ~np.any([b.covers(q.points) for b in panels if b is not a], axis=0)
            e = np.flatnonzero(np.diff(np.array([0, *free.astype(int), 0]))).tolist()
            for i, j in zip(e[::2], e[1::2]):
                if j - i < 5:
                    continue
                k = np.arange(j - i)
                first, last = 1.2 if i else 5.0, 1.2 if j < len(free) else 5.0
                thin = 0.05 + 0.95 * np.minimum(1, np.minimum(k / first, k[::-1] / last)) ** 0.6
                pipe(x, Path3(q.points[i:j], q.normals[i:j]), w * thin, h * thin, ws=wlow)

# (share of the way from the inner to the outer edge, z) -> metres
type Height = Callable[[F64, F64], F64]

@final
class Course:
    """the calm surface of a panel between an inner and an outer edge, both given as (theta,z) polylines from top to
    bottom. o: metres above the skirt, lay the same up under the corset; cut(z): only this share of it is there, the
    rest would look out behind the neighbour.
    rows, share: place 0..1 of the rows from top to bottom and of the columns, q the share at every point"""

    def __init__(self, ei: Points, eo: Points, o: Height, lay: Height, cut: Callable[[F64], F64] | None = None) -> None:
        r = np.linspace(0, 1, 38)

        def f(e: Points) -> F64:
            p: F64 = np.asarray(e, float)
            way = arc_param(p * np.array([0.10, 1.0]))
            return np.stack([PchipInterpolator(way, x)(r) for x in columns(p)], 1)

        i, es = f(ei), f(eo)
        e = np.array([0, 0.006, 0.02, 0.05])
        across = np.concatenate([e, np.linspace(0, 1, 13)[1:-1], 1 - e[::-1]])
        q = across[None, :, None] * (1 if cut is None else cut(i[:, 1])[:, None, None])
        a = i[:, None] * (1 - q) + es[:, None] * q
        self.rows: F64 = r
        self.share: F64 = q[0, :, 0]
        self.q: F64 = np.broadcast_to(q[..., 0], a.shape[:2])
        self.points: F64 = surf(a[..., 0], a[..., 1], o(self.q, a[..., 1]), lay(self.q, a[..., 1]))
        n = gnorm(self.points)
        # +1 when the grid itself faces outwards, away from the axis of the waist
        self.out: int = int(np.sign((n * (self.points - np.array([0, -0.028, 0])) * np.array([1, 1, 0])).sum()))
        self.normals: F64 = n * self.out

def pointed(xs: Mesh, c: Course, p: top_tex.Paint) -> Panel:
    """cloth panel whose edges meet in a point, with the gold piping of both edges. p: what is painted on it"""
    nr, nq = c.points.shape[:2]
    base, n = c.points, c.normals
    uv = np.stack([c.q, np.broadcast_to(1 - c.rows[:, None], c.q.shape)], -1)
    edge = beside_edge(base)
    wide = np.linalg.norm(base[:, :1] - base[:, -1:], axis=2)
    h = top_cloth.drape(p, uv[..., 0], uv[..., 1], 0.24, 0.0014, 0.0029, wide / 0.062) * ss(0.010, 0.022, edge)
    h = np.minimum(h, 0.0004) + 0.00025 * np.exp(-(((edge - 0.0006) / 0.0009) ** 2))
    ps = base + n * h[..., None]
    y = top_cloth.Sheet(
        ps=ps,
        th=0.0010 * (0.6 + 0.4 * ss(1.166, 1.152, base[..., 2])),
        out=c.out,
        uv=uv,
        # all of them where the waist is hollow, else the lower face comes through
        rows=[*range(12), *range(12, nr, 3), nr - 1],
        cols=2,
        r=2,
        ns=n,
    )
    t = y.rep(ss(0, 0.02, c.rows)[:, None] * np.ones((1, nq)))
    _ = xs.add(y.verts, y.faces, wlow(y.verts), y.uvs, y.mats, np.maximum(t, 0.02))
    made = Panel(ps, n)
    wd = np.linalg.norm(ps[:, 0] - ps[:, -1], axis=1)

    def end(w: float) -> int:
        """the row where it gets narrower than w"""
        return int(np.argmax(wd < w)) if (wd < w).any() else nr

    for k in (0, nq - 1):
        line = Path3(ps[:, k], n[:, k])
        d = np.sign((line.sides * (ps[:, nq // 2] - ps[:, k])).sum())
        for off, narrow, w, tall in ((0.0042, 0.0092, 0.0019, 0.0009), (0.0080, 0.0170, 0.0009, 0.0006)):
            e = end(narrow)
            path = Path3(line.points[1:e], line.normals[1:e]).shift(d * off, 0.0001)
            made.lines.append(GoldLine(path, w, tall))
    return made

def _back(xs: Mesh) -> Panel:
    """the short sheet round her back, from hip to hip"""
    th = np.linspace(rad(43), rad(318), 148)
    v = np.array([0, 0.08, *np.linspace(0.18, 0.86, 9), 0.93, 0.975, 0.992, 1.0])
    a = np.abs((th + math.pi) % TAU - math.pi)
    lo = PchipInterpolator([39, 60, 80, 100, 130, 165, 181], [1.124, 1.110, 1.104, 1.104, 1.110, 1.114, 1.110])(
        np.degrees(a)
    )
    zs = 1.1740 + (lo - 1.1740)[None] * v[:, None]
    ths = np.broadcast_to(th, zs.shape)
    # long shallow pipes that open towards the hem at her back
    g = np.degrees(ths)
    pl = 0.0011 * np.sin(np.radians(g) * 14 + 1.1 * np.sin(np.radians(g) * 3.0 + 0.6)) * ss(0.25, 1.0, v)[:, None]
    p = surf(ths, zs, 0.0031 + pl * ss(62, 84, 180 - np.abs(g - 180)))
    ns = -gnorm(p)
    p = p + ns * (0.00025 * np.exp(-((((zs - lo) - 0.0006) / 0.0009) ** 2)))[..., None]
    y = top_cloth.Sheet(ps=p, th=0.0010, out=-1, rows=[*range(8), 9, len(v) - 1], cols=2, r=2, ns=ns)
    t = y.rep(np.maximum(ss(0, 0.1, np.broadcast_to(v[:, None], zs.shape)), 0.02))
    _ = xs.add(y.verts, y.faces, wlow(y.verts), y.uvs, y.mats, t)
    made = Panel(p, ns)
    up = 0.0031 + pl[-1] * ss(62, 84, 180 - np.abs(g[-1] - 180))
    for o, w, h in ((0.0040, 0.0018, 0.0008), (0.0076, 0.0009, 0.0006)):
        made.lines.append(GoldLine(Path3(surf(th, lo + o, up), ns[-1]).shift(0, 0.0002), w, h))
    return made

def peplum(ctx: Ctx, m: Cloths) -> tuple[bpy.types.Object, F64]:
    xs = Mesh()
    gs = Mesh()
    back = _back(xs)

    def e(ls: Points, o: float) -> list[tuple[float, float]]:
        return [(th_of(x, z, o), z) for x, z in ls]

    def band(sd: int, inner: bool) -> list[tuple[float, float]]:  # edge of the diagonal band as (theta,z)
        c, w = top_shape.band_path(1, 9, 1.088, 1.054, 0.0045)
        n = unit(np.stack([c[:, 0] / 0.12**2, (c[:, 1] + 0.028) / 0.10**2, 0 * w + 4.0], 1))
        t = unit(np.gradient(c, axis=0))
        s_ = unit(np.cross(t, n))
        s_ *= np.sign(s_[:, :1])
        q = c + s_ * (w * (-1 if inner else 1) - 0.0020)[:, None]
        return [(sd * th_of(a[0], a[2], 0.0045), a[2]) for a in q[::4]]

    # from below upwards: her right panel, the pointed one that crosses over the centre, her left panel; the pointed
    # one lies over the right panel and slips under the left one; where the sash of the skirt lies over them both keep
    # low. Right and left are only the calm surface: their cloth is the band of the skirt, which begins under the corset
    # and runs on round the hip
    hip: Points = [(0.0600, 1.1740), (0.0785, 1.1420), (0.0945, 1.1140)]
    right = Course(  # broad, narrows into the band
        ei=e([(0.008, 1.1740), (-0.0175, 1.1390), (-0.0415, 1.1120)], 0.0060) + band(-1, True),
        eo=[(-a, z) for a, z in e(hip, 0.0060)] + band(-1, False),
        o=lambda q, _z: 0.0050 + 0 * q,
        lay=lambda q, _z: 0.0010 + 0 * q,
    )
    left = Course(  # band from the hip
        ei=e([(0.034, 1.1740), (0.050, 1.1390), (0.060, 1.1120)], 0.0060) + band(1, True),
        eo=e(hip, 0.0060) + band(1, False),
        o=lambda q, z: lerp(0.0040 - 0.0011 * ss(1.116, 1.134, z), 0.0058, ss(0.22, 0.45, q)),
        lay=lambda q, _z: 0.0015 + 0.0005 * ss(0.22, 0.45, q),
    )
    middle = Course(
        ei=e([(-0.0410, 1.1740), (-0.0175, 1.1390), (0.0035, 1.1090), (0.0250, 1.0780), (0.0460, 1.0490)], 0.0078),
        eo=e([(0.0800, 1.1740), (0.0860, 1.1390), (0.0800, 1.1090), (0.0640, 1.0780), (0.0475, 1.0480)], 0.0078),
        o=lambda q, z: lerp(
            a=0.0074 - 0.0046 * ss(1.098, 1.056, z),
            b=0.0027 - 0.0012 * ss(1.112, 1.130, z),
            t=ss(0.26, 0.50, q),
        ),
        lay=lambda q, _z: 0.0022 - 0.0015 * ss(0.26, 0.50, q),
        cut=lambda z: 0.68 + 0.32 * ss(1.130, 1.098, z),
    )
    over_ = pointed(xs, middle, m.peplum.paint)
    gold(gs, (back, Panel(right.points, right.normals), Panel(left.points, left.normals), over_))
    for sd, c in ((-1, right), (1, left)):
        top_shape.JOINT[sd] = top_shape.Joint(c.rows, c.share, c.points, wlow, CHAINS)
    o = xs.out(ctx, "top_peplum", [m.peplum.material, m.black_in], outline=0.0028, taper=True, sharp=75, fine=0)
    _ = gs.out(ctx, "top_peplum_trim", m.pipe, outline=0.0009, fine=0)
    return o, np.concatenate(xs.verts)

def th_c(x: float, z: float) -> float:
    a = np.linspace(0, math.pi / 2, 361)
    return np.interp(x, corset_point(a, np.full(361, z))[:, 0], a)

def corset_parts(ctx: Ctx, m: Cloths, waist: Waist) -> None:
    """gold cords along the edge of the front, and the buttons"""
    g = Mesh()
    b = Mesh()
    for x in (-1, 1):
        z = np.linspace(1.0, 0.0, 40)
        a = np.array([th_c(0.0503, 1.20)] * 40)
        zz = zbot(a) + 0.0022 + (ztop(a) - zbot(a) - 0.0044) * z
        a = np.array([th_c(0.0510 - 0.0016 * (1 - q), k) for q, k in zip(z, zz)])
        w = np.linalg.norm(corset_point(a + 0.01, zz) - corset_point(a, zz), axis=1) / 0.01
        for o, wide, tall in ((0.0, 0.0019, 0.0009), (0.0036, 0.0009, 0.0006)):
            t = x * (a + o / w)
            n = unit(corset_point(t, zz, 0.01) - corset_point(t, zz, 0.0))
            pipe(g, Path3(waist.point(t, zz, 0.0001), n), wide, tall)
        for z0 in (1.2165, 1.1745):
            a = th_c(0.0400, z0)
            c = waist.point(x * a, z0)
            n = corset_point(x * a, z0, 0.01) - corset_point(x * a, z0, 0.0)
            v, f, u, dk = sunbutton(c + unit(n) * 0.0008, n, 0.0072, 0.0044)
            _ = b.add(v, f, wbody(np.repeat(c[None], len(v), 0)), u, dk=dk)
    _ = g.out(ctx, "top_corset_gold", m.pipe, outline=0.0010, fine=0)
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
    nq: int = 24,
    ns: int = 9,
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
    a = a * (whole / n) / pitch
    # even steps round the oval
    fine = np.linspace(0, TAU, 721)
    way = lengths(np.stack([a * np.sign(np.cos(fine)) * np.abs(np.cos(fine)) ** 0.88, b * np.sin(fine)], 1))
    q = np.interp(np.arange(nq) / nq * float(way[-1]), way, fine)
    for k in range(n):
        t = t_[k]
        m = unit(nn[k] - t * nn[k].dot(t))
        s_ = np.cross(t, m)
        g = phase if k % 2 else phase - math.pi / 2 + 0.25
        e = s_ * math.cos(g) + m * math.sin(g)
        h = np.cross(t, e)
        c = np.sign(np.cos(q)) * np.abs(np.cos(q)) ** 0.88
        ring = cs[k] + t * (a * c)[:, None] + e * (b * np.sin(q))[:, None]
        v, fs, u = tube(ring, ngon(ns), r, up=h, closed=True)
        _ = xs.add(v, fs, wlow(v), u, dk=np.repeat(0.62 * ss(0.45, 0.95, np.abs(np.cos(q))), ns))

def over(ls: Sequence[Point], n: int) -> tuple[F64, F64]:
    """smooth path over the peplum through the places (theta deg, z, metres above the skirt); returns points and
    normals"""
    c = CubicSpline(np.linspace(0, 1, len(ls)), np.asarray(ls, float))(np.linspace(0, 1, n))
    a, z, o = np.radians(c[:, 0]), c[:, 1], c[:, 2]
    p = surf(a, z, o, o + 0.0012)
    return p, unit(surf(a, z, o + 0.01, o + 0.0112) - p + np.array([0, 0, 0.002]))

# profile of a small gold bead
BEAD: Final[Points] = [(math.cos(a), math.sin(a)) for a in np.radians([-72, -45, -18, 8, 32, 54, 74])]

def stud(x: Mesh, p: F64, n: F64, r: float) -> None:
    """small gold bead that holds the end of a chain"""
    vs, fs, us = dome(p, n, r, r * 0.95, nu=18, prof=BEAD)
    _ = x.add(vs, fs, wlow(np.repeat(p[None], len(vs), 0)), us)

def between(a: F64, b: F64, n: int) -> F64:
    """n points in a straight line"""
    return np.linspace(a, b, n)

@final
class Knot:
    """the fan knot at her left hip under a gold bead: its middle, its directions out, up and to the side"""

    def __init__(self) -> None:
        z = 1.1590
        a = th_of(0.0450, z, 0.012)
        self.middle: F64 = surf(a, z, 0.0195)
        n = unit(surf(a, z, 0.03) - surf(a, z, 0.01) + np.array([0, 0, 0.002]))
        u = unit(np.array([0, 0, 1.0]) - n * n[2])
        self.out: F64 = n
        self.up: F64 = u
        self.side: F64 = np.cross(u, n)

def fan(gs: Mesh, os: Mesh, k: Knot) -> None:
    """its orange cloth, the gold cord round it and the two beads"""
    c, n, u = k.middle, k.out, k.up
    q, v = np.meshgrid(np.linspace(-1, 1, 71), np.linspace(0, 1, 13))
    g = q * rad(57)
    rs = 0.0030 + (0.0262 - 0.0016 * np.cos(q * math.pi * 2.5) - 0.0044 * ss(0.80, 1, np.abs(q)) ** 2) * v
    pl = 0.0023 * np.cos(q * math.pi * 5) * v**0.8 + 0.0078 * np.sin(v * math.pi * 0.60) - 0.0030 * v * np.abs(q) ** 2
    pl = pl + 0.0065 * v  # the hips swell under it
    ks = c + k.side * (rs * np.sin(g))[..., None] - u * (rs * np.cos(g))[..., None] + n * pl[..., None]
    nn = gnorm(ks)
    sg = int(np.sign((nn @ n).sum()))
    y = top_cloth.Sheet(ps=ks, th=0.0012, out=sg, uv=np.stack([q * 0.5 + 0.5, 1 - v], -1), cols=2, r=2)
    # it bends with the peplum it lies on; stiff on the hips it sinks 3 cm into it when she kneels
    _ = os.add(y.verts, y.faces, wlow(y.verts), y.uvs)

    def round_(x: F64) -> F64:
        """down the side, along the hem and up again"""
        return np.concatenate([x[1:-1, 0], x[-1], x[-2:0:-1, -1]])

    # one gold cord, round at both corners
    e, f = round_(ks), round_(nn) * sg
    ls = arc_param(e)
    t = np.linspace(0, 1, 120)
    e, f = (np.stack([np.interp(t, ls, x[:, j]) for j in range(3)], 1) for x in (e, f))
    for _k in range(2):
        e[1:-1] = (e[:-2] + 2 * e[1:-1] + e[2:]) / 4
        f[1:-1] = (f[:-2] + 2 * f[1:-1] + f[2:]) / 4
    vs, fs, us = tube(e - unit(f) * 0.0006, ngon(9), 0.00115, up=f[0])
    us[:, 1] *= 45
    _ = gs.add(vs, fs, wlow(vs), us)
    for zz, rr in ((0.0010, 0.0046), (0.0076, 0.0030)):
        vs, fs, us = dome(c + u * zz + n * 0.0012, n, rr, rr * 0.95, nu=24, nv=7)
        _ = gs.add(vs, fs, wlow(np.repeat(c[None], len(vs), 0)), us)

def cords(ctx: Ctx, gs: Mesh, os: Mesh, knot: Knot, chain: F64) -> None:
    """thin orange cords: loops that swing. chain: the front of the gold chain at her left hip, they are tied to it"""

    def at(x: float, z: float) -> tuple[float, float]:
        return (math.degrees(th_of(x, z, 0.010)), z)

    def tie(p: F64) -> F64:
        return chain[np.argmin(np.linalg.norm(chain - p, axis=1))]

    for k, (a, b, bot, o) in enumerate(
        (
            (at(0.0560, 1.150), (74, 1.1235), 1.0920, 0.0105),
            (at(0.0585, 1.147), (80, 1.1190), 1.0735, 0.0125),
            ((74, 1.1235), (103, 1.1230), 1.0850, 0.0105),
        )
    ):
        w = np.linspace(0, 1, 49)
        zz = a[1] + (b[1] - a[1]) * w - (min(a[1], b[1]) - bot) * (1 - np.abs(2 * w - 1) ** 2.5)
        th = np.radians(a[0] + (b[0] - a[0]) * (w + 0.045 * np.sin(TAU * w)))
        ps = top_shape.waist_xyz(th, zz, o)
        top = ps[[0, -1]].mean(0)
        low = ps[ps[:, 2].argmin()]
        nm = f"topcord{k}"
        _ = ctx.chain(nm, "hips", between(top, low, 5), stiff=0.20, damp=0.10, grav=1.0, wind=0.7, radius=0.004)
        # over the gold strands where a bead holds them
        lift = 0.0032 * ss(0.72, 0.94, w)
        lift = lift - 0.0016 * k * (1 - ss(0, 0.3, w)) if k < 2 else lift + 0.0032 * ss(0.28, 0.06, w)
        ps = top_shape.waist_xyz(th, zz, o + lift)
        ps = ps + (tie(ps[-1]) - ps[-1]) * ss(0.72, 1.0, w)[:, None]
        if k == 2:
            ps = ps + (tie(ps[0]) - ps[0]) * ss(0.28, 0.0, w)[:, None]
        else:  # they come out from under the bead and the fan
            c, n, u = knot.middle, knot.out, knot.up
            e = np.stack([c - n * 0.0015 + u * 0.0010, c - n * 0.0012 - u * 0.005 + knot.side * 0.004])
            ps = resample(np.concatenate([e, ps[3:]]), 60)
        vs, fs, us = tube(ps, ngon(8), 0.00118, up=(0, -1, 0))
        y = np.clip((top[2] - vs[:, 2]) / (top[2] - low[2]), 0, 1)
        r_ = ss(0.0, 0.35, y)
        ws = {i: x * (1 - r_) for i, x in wlow(vs).items()}
        for i, ii, ww in ctx.chain_w(nm, y):
            ws[i] = np.zeros(len(vs))
            ws[i][ii] = ww * r_[ii]
        _ = os.add(vs, fs, ws, us)
        out = unit(ps[-1] * np.array([1, 1, 0]) + np.array([0, 0.028, 0]))
        stud(gs, ps[-1] - out * 0.0010, out, 0.0030)

def jewels(ctx: Ctx, m: Cloths) -> None:
    gs = Mesh()
    os = Mesh()

    def d(x: float, z: float) -> float:
        return math.degrees(th_of(x, z, 0.010))

    # chain round the waist: from the bead in a swag across the front, over her right hip, round the back, up her left
    # hip to a stud under the corset
    ps, ns = over(
        ls=[
            (d(0.0440, 1.1585), 1.1585, 0.0118),
            (d(0.022, 1.152), 1.1530, 0.0120),
            (d(-0.004, 1.1475), 1.1465, 0.0122),
            (d(-0.030, 1.1410), 1.1405, 0.0110),
            (d(-0.056, 1.139), 1.1385, 0.0104),
            (-62, 1.1430, 0.0102),
            (-80, 1.1500, 0.0092),
        ],
        n=120,
    )
    links(gs, ps, ns)
    ps, ns = over(
        ls=[
            (-80, 1.1500, 0.0092),
            (-100, 1.1420, 0.0086),
            (-125, 1.1430, 0.0086),
            (-150, 1.1520, 0.0086),
            (-178, 1.1560, 0.0086),
            (-205, 1.1520, 0.0086),
            (-232, 1.1400, 0.0086),
            (-256, 1.1290, 0.0088),
            (-278, 1.1290, 0.0100),
            (-293, 1.1375, 0.0116),
            (-303, 1.1565, 0.0108),
        ],
        n=160,
    )
    links(gs, ps, ns)
    stud(gs, ps[-1] - ns[-1] * 0.0012, ns[-1], 0.0038)
    chain = ps + ns * 0.0030  # its front at her left hip
    knot = Knot()
    fan(gs, os, knot)
    # three gold strands from the corset over the hip
    for k in range(3):
        o = 0.0010 * (k % 2)
        ps, _n = over(
            ls=[
                (47 + 2 * k, 1.1720 - 0.001 * k, -0.0014),
                (46 + 2.2 * k, 1.1650, 0.0010),
                (45.2 + 2.3 * k, 1.1612 - 0.0008 * k, 0.0054),
                (44.5 + 2.5 * k, 1.1530 - 0.0030 * k, 0.0088 + o),
                (52 + 2 * k, 1.1355 - 0.0036 * k, 0.0098 + o),
                (66 + k, 1.1220 - 0.0030 * k, 0.0096 + o),
                (84, 1.1190 - 0.0030 * k, 0.0082 + o),
                (104, 1.1270 - 0.0028 * k, 0.0072 + o),
                (124, 1.1420 - 0.002 * k, 0.0072 + o),
            ],
            n=60,
        )
        vs, fs, us = tube(ps, ngon(8), 0.00125, up=(0, 0, 1))
        _ = gs.add(vs, fs, wlow(vs), us)
    cords(ctx, gs, os, knot, chain)
    # hook, short chain over the swag and little orange charm on her right hip
    ps, ns = over(
        ls=[
            (d(-0.0490, 1.161), 1.1590, 0.0090),
            (d(-0.0530, 1.153), 1.1520, 0.0100),
            (d(-0.0590, 1.143), 1.1420, 0.0168),
            (d(-0.0655, 1.131), 1.1310, 0.0140),
        ],
        n=30,
    )
    links(gs, ps, ns, pitch=0.0066, a=0.0047, b=0.0028, r=0.0008, nq=20, ns=8)
    stud(gs, ps[0] - ns[0] * 0.0012, ns[0], 0.0036)
    charm(ctx, gs, os, [(d(-0.0655, 1.131), 1.1300), (d(-0.0710, 1.1190), 1.1190), (d(-0.0750, 1.1090), 1.1080)])
    _ = gs.out(ctx, "top_jewels", m.gold, outline=0.0010, fine=0)
    _ = os.out(ctx, "top_knot", m.orange, outline=0.0014, fine=0)

def charm(ctx: Ctx, gs: Mesh, os: Mesh, ls: Points) -> None:
    """a flower with a gold drop that hangs through the places ls (theta deg, z)"""
    c = CubicSpline([0, 0.5, 1], np.asarray(ls, float))(np.linspace(0, 1, 8))
    t, z = c[:, 0], c[:, 1]
    h = top_shape.waist_xyz(np.radians(t), z, 0.0125)
    nm = "hipcharm"
    _ = ctx.chain(nm, "hips", between(h[0], h[-1], 4), stiff=0.15, damp=0.08, grav=1.0, wind=0.8, radius=0.005)
    n = unit(top_shape.waist_xyz(rad(t[2]), z[2], 0.0225) - h[2] + np.array([0, 0, 0.002]))
    h = h + n * 0.0015  # it hangs from the last link, in front of the cloth

    def wc(vs: F64) -> Weights:
        ws: Weights = {}
        for i, ii, ww in ctx.chain_w(nm, np.clip((h[0][2] - vs[:, 2]) / (h[0][2] - h[-1][2]), 0, 1)):
            ws[i] = np.zeros(len(vs))
            ws[i][ii] = ww
        return ws

    u = unit(np.array([0, 0, 1.0]) - n * n[2])
    s_ = np.cross(u, n)
    r = np.array([0.0010, 0.0022, 0.0036, 0.0050, 0.0058, 0.0062])
    for k in range(6):
        a = TAU * k / 6
        e = s_ * math.sin(a) + u * math.cos(a)
        vs, fs, us = tube(
            ps=h[2] + e * r[:, None] + n * (0.0006 * np.sin(r / 0.0062 * math.pi) - 0.001)[:, None],
            sec=ngon(10),
            rx=[0.0011, 0.0019, 0.0024, 0.0017, 0.0008, 0.0002],
            ry=[0.0010, 0.0015, 0.0018, 0.0013, 0.0007, 0.0002],
            up=n,
        )
        _ = os.add(vs, fs, wc(vs), us)
    vs, fs, us = dome(h[2], n, 0.0022, 0.0026, nu=18, nv=6)
    _ = gs.add(vs, fs, wc(vs), us)
    q = np.linspace(0, 1, 11)
    wide = PchipInterpolator([0, 0.25, 0.5, 0.78, 0.93, 1], [0.0009, 0.0010, 0.0016, 0.0024, 0.0015, 0.0003])(q)
    vs, fs, us = tube(
        ps=np.stack([np.interp(q * 4, np.arange(5), h[3:, k]) for k in range(3)], 1), sec=ngon(12), rx=wide, up=n
    )
    _ = gs.add(vs, fs, wc(vs), us)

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
    front = blouse(ctx, b, u_)
    yoke(ctx, b, m)
    bib_ = bib(ctx, Chest(b.front_y()), m)
    jabot(ctx, front, m)
    collar(ctx, m)
    waist = corset(ctx, m)
    cravat(ctx, bib_, m)
    brooch(ctx, m)
    armhole_frill(ctx, b, tf, m, capelet(ctx, b, tf, m))
    for sd in "LR":
        sleeve(ctx, m, sd, u_)
    o, v = peplum(ctx, m)
    corset_parts(ctx, m, waist)
    CHAINS.clear()
    jewels(ctx, m)
    under(o, v, CHAINS)
