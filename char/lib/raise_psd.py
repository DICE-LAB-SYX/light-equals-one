from __future__ import annotations

import os
from typing import TYPE_CHECKING, Final, Literal, Protocol, final

from common.bl import driver, fill, find, mesh, read
from common.kinds import F32, F64, Ints
from common.say import say

import numpy as np
from scipy.spatial import cKDTree

if TYPE_CHECKING:
    import bpy

type Way = Literal["LOC_X", "LOC_Y", "LOC_Z", "ROT_Y"]

HERE: Final[str] = os.path.dirname(os.path.abspath(__file__))
FILE: Final[str] = os.environ.get("RAISE_PSD", HERE + "/raise_psd.npz")
REST: Final[str] = HERE + "/raise_psd_rest.npz"  # the nets the shapes were fitted to, hundredths of a millimetre
TERMS: Final[tuple[str, ...]] = (
    "",
    "*8*f",
    "*64*f*f",
    "*25*(j-.035)",
    "*cos(t)",
    "*sin(t)",
    "*8*x",
)
VARS: Final[tuple[str, ...]] = ("h", "hf", "hf", "hj", "ht", "ht", "hx")
# a hanging arm turned by more than 70 degrees: the sleeve is drawn in under the cape
TURN: Final[str] = "smoothstep(1.2,1.95,abs(t))*(1-smoothstep(.17,.26,h))"
# letter in an expression: which way of which bone it is
WAYS: Final[tuple[tuple[str, Way, str], ...]] = (
    ("h", "LOC_Y", "x_el."),
    ("f", "LOC_Z", "x_el."),
    ("x", "LOC_X", "x_el."),
    ("j", "LOC_Y", "x_sh."),
    ("t", "ROT_Y", "upperarm."),
)

def expression(nodes: F64, k: int, d: int) -> str:
    """driver expression of hat k times term d"""
    n = [f"{x:.3f}" for x in nodes]
    e = f"smoothstep({n[k]},{n[k + 1]},h)" + (f"*(1-smoothstep({n[k + 1]},{n[k + 2]},h))" if k + 2 < len(n) else "")
    return e + TERMS[d]

class Carrier(Protocol):
    """What carries a shape from the net a part once had (old, metres) to the net it has now."""

    @property
    def old(self) -> F64: ...
    def __call__(self, shape: F64, /) -> F64: ...

# a part that knows its own old net, and the metres that every raised arm adds to it (cloth that is drawn over the arm
# loses the folds of the rest pose)
type Own = tuple[Carrier, F64]

MAP: Final[dict[str, Own]] = {}

@final
class Carry:
    """moves the shapes of one net to another net of the same garment. Smooth interpolation (local radial functions
    that keep every linear field) between the old points around each new one: with plain nearest neighbours a finer net
    shows the old one as steps"""

    def __init__(self, old: F64, new: F32, k: int = 32) -> None:
        d, near = cKDTree(old).query(new, k=k)
        self.near: Ints = near
        self.count: int = len(old)
        self.far: float = float(d[:, 0].max())
        self.share: F32 = np.empty((len(new), k, 1), np.float32)
        for a in range(0, len(new), 1000):
            i = near[a : a + 1000]
            c = new[a : a + 1000, None]
            h = d[a : a + 1000, -1][:, None, None] + 1e-9
            x = (old[i] - c) / h  # the new point is the origin
            m = len(i)
            left = np.zeros((m, k + 4, k + 4))
            left[:, :k, :k] = -np.linalg.norm(x[:, :, None] - x[:, None], axis=-1)
            left[:, :k, :k] += np.eye(k) * 0.01
            left[:, :k, k] = left[:, k, :k] = 1
            left[:, :k, k + 1 :] = x
            left[:, k + 1 :, :k] = x.transpose(0, 2, 1)
            left[:, k + 1 :, k + 1 :] -= np.eye(3) * 1e-6  # neighbours in one plane
            right = np.zeros((m, k + 4, 1))
            right[:, :k, 0] = -np.linalg.norm(x, axis=-1)
            right[:, k] = 1
            self.share[a : a + 1000] = np.linalg.solve(left, right)[:, :k]

    def __call__(self, i: Ints, d: Ints) -> F32:
        full = np.zeros((self.count, 3), np.float32)
        full[i] = d
        return (full[self.near] * self.share).sum(1)

def _moved(rest: F32, i: Ints, d: Ints, by: Carry | Own | None, raised: bool) -> F32:
    """Where the vertices lie when those of the old net numbered i have gone by d (hundredths of a millimetre)."""
    x = rest.copy()
    if by is None:
        x[i] += d.astype(np.float32) * 1e-5
    elif isinstance(by, Carry):
        x += by(i, d) * 1e-5
    else:
        carry, lift = by
        full = np.zeros((len(carry.old), 3))
        full[i] = d * 1e-5
        x += carry(full) + (lift if raised else 0)
    return x

def _key(rig: bpy.types.Object, o: bpy.types.Object, name: str, x: F32, expr: str, use: str) -> None:
    """One shape of a part: its vertices go to x as far as expr says."""
    b = o.shape_key_add(name=name, from_mix=False)
    fill(b.data, "co", x.ravel())
    b.slider_min, b.slider_max = -10, 10
    b.value = 0.0
    dr = driver(b, "value")
    for letter, way, bone in WAYS:
        if letter not in use:
            continue
        v = dr.variables.new()
        v.name = letter
        v.type = "TRANSFORMS"
        g = v.targets[0]
        g.id = rig
        g.bone_target = bone + name.split(".")[1]
        g.transform_type = way
        g.transform_space = "LOCAL_SPACE"
        if letter == "t":
            g.rotation_mode = "SWING_TWIST_Y"
    dr.expression = expr

def apply(rig: bpy.types.Object) -> None:
    import bpy

    if not os.path.exists(FILE):
        say("raise_psd: no", FILE, "- raised arms keep the plain skin")
        return
    zs = np.load(FILE)
    nodes: F64 = zs["nodes"]
    n = 0
    for q in map(str, zs["parts"]):
        part, s = q.split(":")
        if (o := find(bpy.data.objects, part)) is None:
            say("raise_psd: no part", part)
            continue
        me = mesh(o)
        vs = np.empty(len(me.vertices) * 3, np.float32)
        read(me.vertices, "co", vs)
        rest = vs.reshape(-1, 3)
        i: Ints = zs[q + "|i"]
        by: Carry | Own | None = MAP.get(part)
        if by is not None:
            say("raise_psd:", part, "carries its shapes over by itself")
        elif i.max() >= len(rest) or np.abs(rest[i] - zs[q + "|v"]).max() > 2e-3:
            by = Carry(np.load(REST)[part] * 1e-5, rest)
            say("raise_psd:", part, f"has a new net, shapes carried over ({by.far * 1000:.1f} mm apart at most)")
        if me.shape_keys is None:
            _ = o.shape_key_add(name="Basis", from_mix=False)
        ds: Ints = zs[q + "|d"]
        m = len(nodes) - 1  # (keys, vertices, 3)
        for j in range(len(ds)):
            x = _moved(rest, i, ds[j], by, raised=j < m)
            _key(rig, o, f"UP.{s}.{j % m}{j // m}", x, expression(nodes, j % m, j // m), VARS[j // m])
            n += 1
        if q + "|ti" in zs:
            x = _moved(rest, zs[q + "|ti"], zs[q + "|td"], by, raised=False)
            _key(rig, o, f"TURN.{s}", x, TURN, "ht")
            n += 1
    say("raise_psd:", n, "shapes")
