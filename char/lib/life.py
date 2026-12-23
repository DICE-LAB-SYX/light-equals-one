from __future__ import annotations

from dataclasses import astuple, dataclass
import math
from pathlib import Path
from typing import Final, NamedTuple, final
import zlib

from common.kinds import F32, F64, Complexes
from common.say import say

import numpy as np

HERE: Final[Path] = Path(__file__).resolve().parent
# film frames for which the clock is worked out, steps per frame
F0: Final[int] = -900
F1: Final[int] = 4300
Q: Final[int] = 4

@final
class IdleArm(NamedTuple):
    """Degrees: shoulder up and forward (gu, gf), upper arm along and across its way (a1, a2), elbow, turn round the arm
    (sw), hand along the palm and across it (fx, dv)."""

    gu: float
    gf: float
    a1: float
    a2: float
    el: float
    sw: float
    fx: float
    dv: float

@final
@dataclass(slots=True, frozen=True)
class Idle:
    """What a standing person does without wanting to. side, fwd, up in metres; h.. hips, c.. chest, n.. head (p, r, y:
    pitch, roll, yaw) in degrees."""

    side: float
    fwd: float
    up: float
    hp: float
    hr: float
    hy: float
    cp: float
    cr: float
    cy: float
    np: float
    nr: float
    ny: float
    left: IdleArm
    right: IdleArm

    def arm(self, sd: str) -> IdleArm:
        return self.left if sd == "L" else self.right

# the channels in life.npz, in the order of the fields above
CHANNELS: Final[tuple[str, ...]] = (
    *("side", "fwd", "up", "hp", "hr", "hy", "cp", "cr", "cy", "np", "nr", "ny"),
    *(name + sd for sd in "LR" for name in IdleArm._fields),
)

@final
class Life:
    def __init__(self, seed: int = 0, burst: float = 0.80) -> None:
        with np.load(HERE / "life.npz") as zs:
            if tuple(map(str, zs["ch"])) != CHANNELS:
                raise ValueError("life.npz has other channels than Idle")
            hz: F64 = zs["hz"]
            a: Complexes = zs["stand"]
        r = np.random.default_rng(5600 + seed)
        m, ks, n = map(int, a.shape)
        sub = 2
        use = slice(0, 14)  # up to 2.3 Hz; what is faster is mostly the camera of the recording
        f: F64 = np.concatenate(
            [(hz[use] + (r.random(m)[use] - 0.5) * 0.12 + (j - 0.5) / sub / 6.0) for j in range(sub)]
        )
        f = np.repeat(np.maximum(f, 0.05), ks).astype(float, copy=False)
        ph = r.random(len(f)) * 2 * math.pi
        # frequency, own phase, complex strength of every channel
        cs = np.concatenate([a[use].reshape(-1, n)] * sub) / math.sqrt(sub)
        self.w: F64 = 2 * math.pi * f
        self.re: F32 = cs.real.copy()
        self.im: F32 = cs.imag.copy()
        self.ph: F64 = ph
        x = np.arange(F0, F1, 1.0 / Q) / 24.0
        g = np.zeros_like(x)  # the clock: a lazy noise decides how fast time runs
        for k in range(26):
            fr = 0.12 + 0.052 * k
            g += math.exp(-(((fr - 0.45) / 0.42) ** 2)) * np.cos(
                2 * math.pi * (fr + 0.02 * r.random()) * x + 6.283 * r.random()
            )
        g /= g.std()
        rate: F64 = np.exp(burst * g)
        rate = rate / (1 + (rate / 3.4) ** 2) ** 0.5
        rate /= rate.mean()
        self.t: F64 = np.r_[0, np.cumsum((rate[1:] + rate[:-1]) / 2)] / Q / 24.0
        self._known: dict[float, Idle] = {}

    def clock(self, t: float) -> float:
        q = (min(max(t, F0), F1 - 2) - F0) * Q
        i = int(q)
        return self.t[i] + (self.t[i + 1] - self.t[i]) * (q - i)

    def at(self, t: float) -> Idle:
        if (d := self._known.get(t)) is None:
            a = self.w * self.clock(t) + self.ph
            v: list[float] = (np.cos(a) @ self.re - np.sin(a) @ self.im).tolist()
            d = Idle(*v[:12], left=IdleArm(*v[12:20]), right=IdleArm(*v[20:]))
            if len(self._known) > 6000:
                self._known.clear()
            self._known[t] = d
        return d

_L: Final[dict[int, Life]] = {}

def life(seed: int = 0) -> Life:
    if seed not in _L:
        _L[seed] = Life(seed)
    return _L[seed]

@final
class _Noise(NamedTuple):
    turn: F64  # per frame
    phase: F64
    size: F64

@final
class Vary:
    """The same for a walk: no stride is a copy of the one before. at(name,t,period) is a slow noise with standard
    deviation 1 (one line for every name), about one new value per stride."""

    def __init__(self, seed: int = 0) -> None:
        self.seed: int = seed
        self.noises: dict[tuple[str, float], _Noise] = {}

    def at(self, name: str, t: float, period: float = 30.0) -> float:
        if (q := self.noises.get((name, period))) is None:
            r = np.random.default_rng(zlib.crc32(f"{name}{self.seed}".encode()))
            f = np.linspace(0.10, 0.95, 9) / period
            f = f * (1 + 0.12 * (r.random(9) - 0.5))
            a: F64 = np.exp(-((np.linspace(0.10, 0.95, 9) / 0.75) ** 2))
            a /= math.sqrt((a * a).sum() / 2)
            q = self.noises[name, period] = _Noise(2 * math.pi * f, r.random(9) * 2 * math.pi, a)
        return float((q.size * np.cos(q.turn * t + q.phase)).sum())

def _flat(z: Idle) -> list[float]:
    *trunk, left, right = astuple(z)
    return [*trunk, *left, *right]

def _report() -> None:
    """How much and how fast she moves by herself, to be compared with the recordings."""
    one = Life()
    xs = np.array([_flat(one.at(float(f))) for f in np.arange(0, 3218)])
    v = np.diff(xs, axis=0) * 24
    say(" ".join(f"{c:>6s}" for c in CHANNELS[:20]))
    u = np.array([1000.0 if c in ("side", "fwd", "up") else 1.0 for c in CHANNELS])
    say(" ".join(f"{a:6.2f}" for a in (xs.std(0) * u)[:20]), " rms")
    say(" ".join(f"{a:6.2f}" for a in (v.std(0) * u)[:20]), " rms speed")
    for n, c in (
        ("pelvis", ("hp", "hr", "hy")),
        ("chest", ("cp", "cr", "cy")),
        ("head", ("np", "nr", "ny")),
        ("sway", ("side", "fwd")),
    ):
        z = np.linalg.norm(v[:, [CHANNELS.index(k) for k in c]], axis=1)
        half, slow, fast = (float(np.percentile(z, p)) for p in (50, 20, 90))
        say(n, "median", round(half, 4), "p90/50", round(fast / half, 2), "p20/50", round(slow / half, 2))

if __name__ == "__main__":
    _report()
