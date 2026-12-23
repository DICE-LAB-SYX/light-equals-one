from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
import math
from typing import Final, Literal, NamedTuple, final, overload

from common.kinds import F64, Floats, Row

import numpy as np

STEP: Final[float] = 0.74  # metres per step for a person of size 1

type Side = Literal["R", "L"]
type Left = Literal["hang", "clasp", "cane", "child", "strap", "basket", "staff"]

class Stuff(IntEnum):
    """What a triangle is made of, as it is written into the drawings of the people."""

    SKIN = 0
    HAIR = 1
    EYE = 2
    BOOT = 3
    WOOD = 4
    METAL = 5
    ROPE = 6
    SACK = 7
    STRAW = 8
    PAPER = 20
    CAPS = 21
    STAFF = 22
    CLOTH = 30
    LINING = 31

class Frame(NamedTuple):
    """Where a part of the body is and how it is turned (3x3)."""

    at: F64
    turn: F64

class Arm(NamedTuple):
    shoulder: F64
    elbow: F64
    wrist: F64

class Staff(NamedTuple):
    """The point of the staff at height z above its foot is at + lean * z + (0, 0, lift)."""

    at: F64
    lean: F64
    lift: float

class Cane(NamedTuple):
    foot: F64
    top: F64

class Leg(NamedTuple):
    hip: F64
    knee: F64
    foot: F64
    pitch: float
    turn: float

class Cone(NamedTuple):
    """A round cone from a to b, as thick as ra and rb at its ends."""

    a: F64
    b: F64
    ra: float
    rb: float

@dataclass(slots=True)
class Pose:
    pelvis: Frame
    waist: Frame
    chest: Frame
    shoulders: Frame
    neck: Frame
    head: Frame
    staff: Staff
    cane: Cane | None
    arm_r: Arm
    arm_l: Arm
    grip_r: F64
    grip_l: F64
    legs: tuple[Leg, Leg]
    k: float  # how thick the body is, 1 = its real size
    zr: float  # length of the trunk against that of a grown-up
    up: float = 0.0  # how far the lamp is lifted
    f: float = 0.0  # frame of the simulation

    def arm(self, side: Side) -> Arm:
        return self.arm_r if side == "R" else self.arm_l

@overload
def ss(x: float, a: float, b: float) -> float: ...
@overload
def ss(x: Floats, a: float, b: float) -> F64: ...
def ss(x: float | Floats, a: float, b: float) -> float | F64:
    t: float | F64 = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)

def rot(ax: Literal["x", "y", "z"], a: float) -> F64:
    c, s = math.cos(a), math.sin(a)
    if ax == "x":
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], float)
    if ax == "y":
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], float)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], float)

def unit(v: Row) -> F64:
    d: F64 = np.asarray(v, float)
    return d / (np.linalg.norm(d) + 1e-9)

def frame_to(z: Row, hint: Row = (0, 1, 0)) -> F64:
    """right-handed frame whose +z runs along z and whose +y leans towards hint"""
    z = unit(z)
    y = np.asarray(hint, float) - z * np.dot(hint, z)
    y = unit(y) if np.linalg.norm(y) > 1e-5 else unit(np.cross(z, (1, 0, 0)))
    return np.stack([np.cross(y, z), y, z], 1)

def ik(a: Row, c: Row, l1: float, l2: float, pole: Row) -> tuple[F64, F64]:
    """two bones from a to c; the joint between them points towards pole"""
    start: F64 = np.asarray(a, float)
    end: F64 = np.asarray(c, float)
    d = end - start
    ls = float(np.linalg.norm(d))
    m = (l1 + l2) * 0.9985
    if ls > m:
        end = start + d / ls * m
        ls = m
    e = d / (np.linalg.norm(d) + 1e-9)
    x = (l1 * l1 - l2 * l2 + ls * ls) / (2 * ls + 1e-9)
    h = math.sqrt(max(l1 * l1 - x * x, 0))
    p = np.asarray(pole, float) - e * np.dot(pole, e)
    return start + e * x + unit(p) * h, end

@final
@dataclass(slots=True)
class Body:
    """height factor (1 = 1.77 m), width of the shoulders, bulk girth, lean radians the back is bent, head size of the
    head, legs share of the height, left: what the left hand does, gaze (yaw,pitch) of the head, tilt of the staff
    (x,y), carry: where the staff is held (x,y)"""

    height: float = 1.0
    width: float = 1.0
    bulk: float = 1.0
    lean: float = 0.05
    head: float = 1.0
    legs: float = 1.0
    left: Left = "hang"
    gaze: tuple[float, float] = (0, 0)
    tilt: tuple[float, float] = (0, 0)
    sway: float = 1.0
    seed: int = 0
    stance: float = 0.0
    carry: tuple[float, float] = (-0.385, -0.30)

    # ---- feet
    def foot(self, p: float, walk: float) -> tuple[float, float, float]:
        """ankle position (y,z) and pitch of the foot (rad, + = toe down) at phase p of its own cycle; the sole never
        slides over the ground"""
        hs = self.height
        v = 2 * STEP
        ah = 0.082 * hs
        ball = 0.135 * hs
        heel = 0.060 * hs
        y0s = -0.365

        def st(q: float) -> tuple[float, float, float]:
            y = y0s + v * q
            if q < 0.07:
                a = -0.36 * (1 - q / 0.07) ** 1.3
                return y - heel * (1 - math.cos(a)) - ah * math.sin(a) * 0.6, ah + heel * math.sin(-a) * 1.0, a
            a = 1.02 * max(0, (q - 0.36) / 0.24) ** 1.6 if q > 0.36 else 0.0
            c_, s_ = math.cos(a), math.sin(a)
            vy, vz = ball, ah - 0.012
            return y - ball + vy * c_ - vz * s_ * 1.0 + 0.0, 0.012 + vz * c_ + vy * s_, a

        if p < 0.60:
            y, z, a = st(p)
        else:
            q = (p - 0.60) / 0.40
            y0, z0, a0 = st(0.5999)
            y1, z1, a1 = st(0.0)
            e = q * q * (3 - 2 * q)
            y = y0 + (y1 - y0) * (e * 0.85 + q * 0.15)
            z = z0 * (1 - e) + z1 * e + 0.055 * hs * math.sin(math.pi * q) * (1 - 0.35 * q)
            a = a0 * (1 - ss(q, 0, 0.62)) + a1 * ss(q, 0.45, 1.0)
        return y * walk, ah + (z - ah) * walk, a * walk

    def pose(
        self,
        ph: float,
        walk: float = 1.0,
        up: float = 0.0,
        arm: float = 1.0,
        fat: float = 1.0,
        t: float = 0.0,
        arm_l: float | None = None,
    ) -> Pose:
        """ph phase of the walk, walk 0 standing .. 1 walking, up 0..1 the lamp is lifted, arm 0 hanging .. 1 holding
        the staff (arm_l: the same for the left one), fat 0..1 a thin body inside the clothes grows to its size (for
        dressing), t seconds for slow idle motion"""
        h = self.height
        w = walk
        ps = 2 * math.pi
        lg = self.legs
        k = 0.35 + 0.65 * fat
        s1 = math.sin(ps * (ph - 0.05))
        idle = math.sin(t * 1.7 + self.seed) * 0.5 + math.sin(t * 0.9 + 2 * self.seed) * 0.5
        c2 = math.cos(2 * ps * (ph - 0.03))
        hz = 0.945 * lg * h - 0.014 * h * (1 - w) - 0.030 * h * w - 0.020 * h * w * c2
        hx = (-0.017 * s1 * w * self.sway) + (1 - w) * (0.028 * self.stance + 0.006 * idle)
        os = np.array([hx, 0.0, hz])
        py = 0.11 * math.cos(ps * ph) * w
        roll = 0.045 * math.sin(ps * (ph - 0.02)) * w * self.sway + (1 - w) * 0.05 * self.stance
        # spine: arc that starts upright at the hips and bows forward to `lean`
        ln = self.lean + 0.045 * w
        ts = 0.560 * h * (1.77 - 0.945 * lg) / (1.77 - 0.945)

        def spine(z: float) -> Frame:
            """point of the trunk, z above the hips; the trunk is bent and twisted"""
            n = 12
            q = np.array([0.0, 0.0])
            dz = z / n
            for i in range(n):
                a = ln * ss((i + 0.5) / n * z / ts, -0.1, 1.05)
                q = q + np.array([-math.sin(a), math.cos(a)]) * dz
            a = ln * ss(z / ts, -0.1, 1.05)
            u = z / ts
            yaw = py * (1 - u * 1.75)
            r = rot("z", yaw) @ rot("y", roll * (1 - 1.5 * u)) @ rot("x", a * 1.0)
            return Frame(os + np.array([0, q[0], q[1]]), r)

        zr = ts / 0.560
        pelvis = spine(0.0)
        waist = spine(0.13 * zr)
        chest = spine(0.33 * zr)
        shl = spine(0.505 * zr)
        neck = spine(0.560 * zr)
        gy, gp = self.gaze
        nod = 0.03 * math.sin(2 * ps * ph + 0.8) * w + 0.02 * idle * (1 - w)
        rh = (
            rot("z", gy + py * 0.2 + 0.03 * math.sin(t * 0.8 + self.seed * 3))
            @ rot("x", ln * 0.50 - gp * 0.9 + nod)
            @ rot("y", 0.03 * math.sin(ps * ph) * w + 0.04 * math.sin(self.seed * 7.7))
        )
        hd = neck.at + rh @ np.array([0, -0.018, 0.158 * self.head * zr])
        # arms
        l1, l2 = 0.292 * h * (0.9 + 0.1 * zr), 0.262 * h * (0.9 + 0.1 * zr)
        ws = 0.178 * self.width * h * k
        shr = 0.045 * up
        s_r, s_l = [shl.at + shl.turn @ np.array([q * ws, 0.0, (shr if q < 0 else shr * 0.5)]) for q in (-1, 1)]
        # the light goes a little ahead of its bearer, so that it falls on face, hands and chest
        bob = 0.026 * abs(math.cos(ps * ph)) * w - 0.012
        g0 = np.array([self.carry[0] * (1 - 0.10 * (1 - min(1, h))), self.carry[1] - 0.30 * self.lean, 1.30 * h + bob])
        lamp_up = 0.80 * up
        x0 = np.array([g0[0] * (1 - 0.60 * up) - 0.02 * up, g0[1] * (1 - 0.18 * up), 0.0])
        lift = 0.022 * abs(math.sin(ps * ph)) * w + lamp_up
        tz = np.array([self.tilt[0], self.tilt[1], 1.0])
        tz = tz / tz[2]

        def on(z: float) -> F64:
            return np.array([x0[0] + tz[0] * (z - 1.3 * h), x0[1] + tz[1] * (z - 1.3 * h), z])

        gr = on(g0[2] + 0.585 * up * h)

        def hang(q: int) -> F64:
            return (s_r if q < 0 else s_l) + np.array(
                [
                    q * ((0.055 + 0.02 * self.bulk) * k + 0.26 * (1 - fat)),
                    -0.03 - 0.10 * math.sin(ps * (ph + (0.0 if q < 0 else 0.5))) * w * 0.55,
                    -(l1 + l2) * 0.985,
                ]
            )

        c0 = chest.at

        def way(a: F64, b: F64, q: int, at: float) -> F64:
            """a hand on its way from a to b, in a curve before the chest"""
            near, far = np.array([q * 0.045, -0.235, -0.13]), np.array([q * 0.055 - 0.03, -0.45, -0.06])
            ts_ = [a, a, c0 + near, c0 + far, b, b]
            i = min(int(at * 3), 2)
            u = at * 3 - min(int(at * 3), 2)
            return 0.5 * (
                (2 * ts_[i + 1])
                + (-ts_[i] + ts_[i + 2]) * u
                + (2 * ts_[i] - 5 * ts_[i + 1] + 4 * ts_[i + 2] - ts_[i + 3]) * u * u
                + (-ts_[i] + 3 * ts_[i + 1] - 3 * ts_[i + 2] + ts_[i + 3]) * u**3
            )

        r_t = way(hang(-1), gr, -1, arm)
        a_l = float(np.clip((arm_l if arm_l is not None else arm), 0, 1))
        e_r, w_r = ik(
            a=s_r,
            c=r_t + (np.array([0.050, 0.050, -0.030]) * arm),
            l1=l1,
            l2=l2,
            pole=(-0.55 - 0.2 * up, 0.55 - 0.55 * up, -0.85 + 0.35 * up),
        )
        cane = None
        lf = self.left
        pole: Row = (0.55, 0.60, -0.6)
        if lf == "hang":
            g = hang(1)
        elif lf == "clasp":
            g = way(hang(1), chest.at + chest.turn @ np.array([0.035, -0.175 * self.bulk - 0.02, 0.045]), 1, a_l)
            pole = (0.7, 0.25, -0.8)
        elif lf == "strap":
            g = way(
                a=hang(1),
                b=chest.at + chest.turn @ np.array([0.115 * self.width, -0.165 * self.bulk - 0.02, 0.09]),
                q=1,
                at=a_l,
            )
            pole = (0.6, 0.4, -0.9)
        elif lf == "basket":
            g = way(hang(1), waist.at + np.array([0.150, -0.29 * self.bulk - 0.02, 0.115]), 1, a_l)
            pole = (0.8, 0.5, -0.5)
        elif lf == "staff":
            g = way(hang(1), on(g0[2] - 0.27), 1, a_l)
            pole = (0.6, 0.1, -0.9)
        elif lf == "child":
            g = s_l + np.array([0.205, -0.03, -0.475 * h])
            g = way(hang(1), g, 1, a_l) if a_l < 1 else g
            pole = (0.4, 0.8, -0.2)
        else:  # the cane is planted with the left foot, goes back with the ground, swings forward
            p = (ph + 0.5 + 0.04) % 1
            yc = -0.76 + 2 * STEP * p if p < 0.55 else -0.76 + 2 * STEP * 0.55 * (1 - ss(p, 0.55, 1.0))
            foot_ = np.array(
                [0.335, yc * w - 0.42 * (1 - w), 0.0 if p < 0.55 else 0.075 * math.sin(math.pi * (p - 0.55) / 0.45) * w]
            )
            top = s_l + np.array([0.115, -0.31, -0.375])
            cane = Cane(foot_, top)
            g = way(hang(1), top, 1, a_l)
            pole = (0.6, 0.7, -0.4)
        if up > 0 and lf not in ("cane", "child"):
            u_ = min(1, up * 1.15)
            g = g * (1 - u_) + on(max(1.03 * h, lift + 0.36)) * u_
            pole = np.array(pole) * (1 - u_) + np.array((0.75, 0.05, -0.75)) * u_
        elif up > 0:
            g = g + np.array([0, -0.02, 0.05]) * up
        e_l, w_l = ik(
            a=s_l,
            c=g + np.array([-0.0, 0.045, -0.01]) * (0 if lf in ("hang", "child") else 1) * a_l,
            l1=l1,
            l2=l2,
            pole=pole,
        )
        # legs
        l1s, l2s = 0.438 * h * lg, 0.424 * h * lg
        st = (1 - w) * np.array([[0.0, -0.045], [0.02, 0.075]])

        def leg(i: int, q: int, p: float) -> Leg:
            hip = os + pelvis.turn @ np.array([q * 0.092 * h * k, 0, -0.02])
            y, z, a = self.foot(p, w)
            f = np.array([q * (0.085 + 0.012 * (1 - w)) * h + hx * 0.35, (y * 1.0 + st[i][1]) + 0.01, z])
            kn, _an = ik(hip, f, l1s, l2s, (q * 0.10, -1, 0.05))
            return Leg(hip, kn, f, a, q * (0.10 + 0.10 * (1 - w)))

        return Pose(
            pelvis=pelvis,
            waist=waist,
            chest=chest,
            shoulders=shl,
            neck=neck,
            head=Frame(hd, rh),
            staff=Staff(x0, tz, lift),
            cane=cane,
            arm_r=Arm(s_r, e_r, w_r),
            arm_l=Arm(s_l, e_l, w_l),
            grip_r=gr,
            grip_l=g,
            legs=(leg(0, -1, ph % 1), leg(1, 1, (ph + 0.5) % 1)),
            k=k,
            zr=zr,
        )

    def prims(self, o: Pose, fat: float = 1.0) -> list[Cone]:
        """the body as round cones, for the cloth"""
        hs = self.height
        k = 0.30 + 0.70 * fat
        b = self.bulk
        ls: list[Cone] = []

        def on(part: Frame, x: float, y: float, z: float = 0) -> F64:
            return part.at + part.turn @ np.array([x, y, z])

        ws = self.width
        for q in (-1, 1):
            waist = on(o.waist, q * 0.055 * k * b, 0.0)
            chest = on(o.chest, q * 0.080 * k * ws, -0.004)
            ls.append(Cone(on(o.pelvis, q * 0.075 * k, 0.012), waist, 0.118 * k * b, 0.108 * k * b))
            ls.append(Cone(waist, chest, 0.108 * k * b, 0.112 * k * b**0.6))
            ls.append(Cone(chest, on(o.shoulders, q * 0.085 * k * ws, 0.006, -0.035), 0.112 * k * b**0.6, 0.086 * k))
            # trapezius, shoulder
            ls.append(
                Cone(
                    a=on(o.neck, q * 0.030 * k, 0.012, -0.012),
                    b=on(o.shoulders, q * 0.165 * k * ws, 0.008, 0.012),
                    ra=0.052 * k,
                    rb=0.060 * k,
                )
            )
        ls.append(Cone(on(o.chest, 0, 0.03), on(o.shoulders, 0, 0.03), 0.10 * k, 0.075 * k))  # back
        h, r = o.head
        ls.append(Cone(o.neck.at, h + r @ np.array([0, 0.01, -0.05 * self.head]), 0.056 * k, 0.062 * k))
        q = self.head * (0.45 + 0.55 * fat)
        ls.append(
            Cone(
                a=h + r @ np.array([0, 0.022, 0.030]) * self.head,
                b=h + r @ np.array([0, -0.018, -0.010]) * self.head,
                ra=0.103 * q,
                rb=0.090 * q,
            )
        )
        ls.append(
            Cone(
                a=h + r @ np.array([0, -0.018, -0.010]) * self.head,
                b=h + r @ np.array([0, -0.040, -0.075]) * self.head,
                ra=0.086 * q,
                rb=0.052 * q,
            )
        )
        for s_, e, w in (o.arm_r, o.arm_l):
            g = w + unit(w - e) * 0.085 * hs
            ls += [
                Cone(s_, e, 0.056 * k, 0.045 * k),
                Cone(e, w, 0.045 * k, 0.034 * k),
                Cone(w, g, 0.036 * k, 0.036 * k),
            ]
        for hip, kn, f, a, _tw in o.legs:
            ls += [
                Cone(hip, kn, 0.084 * k * b, 0.058 * k),
                Cone(kn, f + np.array([0, 0, 0.03]), 0.060 * k, 0.059 * k),
                Cone(
                    a=f + rot("x", a) @ np.array([0, 0.045, -0.035]),
                    b=f + rot("x", a) @ np.array([0, -0.135, -0.045]),
                    ra=0.046 * k,
                    rb=0.040 * k,
                ),
                Cone(
                    a=f + rot("x", a) @ np.array([0, 0.012, 0.02]),
                    b=f + rot("x", a) @ np.array([0, 0.014, 0.13]),
                    ra=0.052 * k,
                    rb=0.060 * k,
                ),
            ]
        return ls
