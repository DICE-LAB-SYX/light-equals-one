from __future__ import annotations

import os
from typing import TYPE_CHECKING, Final, Literal

from common.bl import driver, fill, find, mesh, read
from common.kinds import F32, F64, Ints
from common.say import say

import numpy as np

if TYPE_CHECKING:
    import bpy

type Way = Literal["LOC_X", "LOC_Y", "LOC_Z", "ROT_Y"]

HERE: Final[str] = os.path.dirname(os.path.abspath(__file__))
FILE: Final[str] = os.environ.get("RAISE_PSD", HERE + "/raise_psd.npz")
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

def _key(
    rig: bpy.types.Object, o: bpy.types.Object, name: str, rest: F32, i: Ints, d: Ints, expr: str, use: str
) -> None:
    """One shape of a part: its vertices i go by d (hundredths of a millimetre) as far as expr says."""
    x = rest.copy()
    x[i] += d.astype(np.float32) * 1e-5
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
        if i.max() >= len(rest) or np.abs(rest[i] - zs[q + "|v"]).max() > 2e-3:
            say("raise_psd:", part, "has another shape than raise_psd.npz was fitted to. SKIPPED")
            continue
        if me.shape_keys is None:
            _ = o.shape_key_add(name="Basis", from_mix=False)
        ds: Ints = zs[q + "|d"]
        m = len(nodes) - 1  # (keys, vertices, 3)
        for j in range(len(ds)):
            _key(rig, o, f"UP.{s}.{j % m}{j // m}", rest, i, ds[j], expression(nodes, j % m, j // m), VARS[j // m])
            n += 1
        if q + "|ti" in zs:
            _key(rig, o, f"TURN.{s}", rest, zs[q + "|ti"], zs[q + "|td"], TURN, "ht")
            n += 1
    say("raise_psd:", n, "shapes")
