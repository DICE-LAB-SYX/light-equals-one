from __future__ import annotations

import math
from typing import Final

from char.lib import toon
from char.lib.rig import LENS, ROUND, Ctx, Faces, Weights, ellipsoid, grid, smooth_path, sweep
from common.bl import put, tree
from common.kinds import F64, Point

import bpy
import numpy as np

RIBS: Final[int] = 24  # of the skirt
ROWS: Final[int] = 40

def build(ctx: Ctx) -> None:
    skin, hair, iv, bk, org = (toon.toon(n, n) for n in ("skin", "hair", "ivory", "black", "orange"))
    _ = toon.toon("gold", "gold")
    put(tree(hair).nodes["TOON"].inputs["Spec"], 0.0)
    vs, fs, uv = ellipsoid((0, -0.012, 1.585), (0.073, 0.088, 0.108))
    _ = ctx.mesh("p_head", vs, fs, skin, "head", uv)
    vs, fs, uv = ellipsoid((0, 0.018, 1.612), (0.092, 0.10, 0.112))
    over = [f for f in fs if not all(vs[i, 1] < -0.035 and vs[i, 2] < 1.64 for i in f)]
    _ = ctx.mesh("p_cap", vs, over, hair, "head", uv)
    vs, fs, uv, _u = sweep([(0, 0.01, 1.40), (0, 0.006, 1.50)], ROUND, [0.04, 0.036])
    _ = ctx.mesh("p_neck", vs, fs, iv, "neck")
    prof = np.array(
        [
            (0.965, 0.10, 0.085),
            (1.06, 0.085, 0.07),
            (1.14, 0.078, 0.064),
            (1.22, 0.092, 0.078),
            (1.30, 0.115, 0.09),
            (1.38, 0.125, 0.075),
            (1.415, 0.06, 0.05),
        ]
    )

    def tor(u: F64, v: F64) -> tuple[F64, F64, F64]:
        z, a, b = (np.interp(v, np.linspace(0, 1, len(prof)), prof[:, k]) for k in range(3))
        return a * np.cos(2 * np.pi * u), b * np.sin(2 * np.pi * u), z

    vs, fs, uv = grid(32, 24, tor, True)
    z = vs[:, 2]
    idx = np.arange(len(vs))
    w1 = np.clip((z - 1.06) / 0.10, 0, 1)
    w2 = np.clip((z - 1.20) / 0.12, 0, 1)
    _ = ctx.mesh(
        name="p_torso",
        v=vs,
        fs=fs,
        mats=[iv, bk],
        weights=[("hips", idx, 1 - w1), ("spine", idx, w1 * (1 - w2)), ("chest", idx, w1 * w2)],
        uv=uv,
        mat_idx=[1 if 1.10 < vs[f[0], 2] < 1.225 else 0 for f in fs],
    )
    for s, sd in ((1, "L"), (-1, "R")):
        ps = [
            (s * 0.128, 0.01, 1.398),
            (s * 0.165, 0.012, 1.27),
            (s * 0.196, 0.014, 1.130),
            (s * 0.236, 0.004, 1.02),
            (s * 0.272, -0.006, 0.925),
        ]
        width = np.interp(np.linspace(0, 1, 20), [0, 0.35, 0.52, 0.6, 1], [0.045, 0.062, 0.050, 0.036, 0.032])
        vs, fs, uv, u = sweep(smooth_path(ps, 20), ROUND, width)
        w = np.clip((u - 0.52) / 0.10 + 0.5, 0, 1)
        i = np.arange(len(vs))
        _ = ctx.mesh("p_arm" + sd, vs, fs, iv, [("upperarm." + sd, i, 1 - w), ("forearm." + sd, i, w)], uv)
        vs, fs, uv = ellipsoid((s * 0.302, -0.014, 0.86), (0.022, 0.03, 0.075))
        _ = ctx.mesh("p_hand" + sd, vs, fs, skin, "hand." + sd)
        vs, fs, uv = ellipsoid((s * 0.05, -0.05, 0.05), (0.036, 0.11, 0.05))
        _ = ctx.mesh("p_boot" + sd, vs, fs, iv, "foot." + sd)
    skirt(ctx, [iv, bk, org])
    locks(ctx, hair)
    for item in range(16):
        a = 2 * math.pi * item / 16
        vs, fs, uv, _u = sweep(
            p=[
                (0.088, -0.012 + 0.008 * math.cos(a), 1.64 + 0.008 * math.sin(a)),
                (0.096, -0.012 + 0.032 * math.cos(a), 1.64 + 0.032 * math.sin(a)),
            ],
            section=ROUND,
            width=[0.004, 0.0065],
        )
        _ = ctx.mesh(f"p_pet{item:02d}", vs, fs, org, "head", outline=0.001)

def flare(z: float) -> float:
    """radius of the skirt at a height"""
    return float(np.interp(1.14 - z, [0, 0.15, 0.5, 0.98], [0.082, 0.15, 0.30, 0.47]))

def skirt(ctx: Ctx, mats: list[bpy.types.Material]) -> None:
    """a bell in stripes that hangs on RIBS chains, every point on the two next to it"""
    names: list[str] = []
    for i in range(RIBS):
        a = 2 * math.pi * i / RIBS
        names.append(
            ctx.chain(
                name=f"skirt#{i:02d}",
                parent="hips",
                pts=[
                    (flare(z) * math.cos(a), flare(z) * 0.92 * math.sin(a) + 0.005, z)
                    for z in np.linspace(1.13, 0.17, 9).tolist()
                ],
                stiff=0.10,
                damp=0.05,
                wind=0.6,
                group="skirt",
                radius=0.02,
            )
        )
    ns = RIBS * 6
    ang = [2 * math.pi * i / ns for i in range(ns)]
    vs: list[Point] = []
    for j in range(ROWS):
        v = j / (ROWS - 1)
        z = 1.13 - 0.96 * v
        for i, a in enumerate(ang):
            r = flare(z) * (1 + 0.03 * v * math.sin(i * 2 * math.pi / 6 * 2))
            vs.append((r * math.cos(a), r * 0.92 * math.sin(a) + 0.005, z))
    fs: Faces = [
        (j * ns + i, j * ns + (i + 1) % ns, (j + 1) * ns + (i + 1) % ns, (j + 1) * ns + i)
        for j in range(ROWS - 1)
        for i in range(ns)
    ]
    ii = np.arange(len(vs))
    col = ii % ns / 6
    vv = np.repeat(np.linspace(0, 1, ROWS), ns)
    c0 = np.floor(col).astype(int) % RIBS
    f = col - np.floor(col)
    weights: Weights = []
    for c in range(RIBS):
        for idx_, wt in ((ii[c0 == c], 1 - f[c0 == c]), (ii[(c0 + 1) % RIBS == c], f[(c0 + 1) % RIBS == c])):
            for b, k, w in ctx.chain_w(names[c], vv[idx_]):
                weights.append((b, idx_[k], w * wt[k]))
    _ = ctx.mesh(
        name="p_skirt",
        v=np.array(vs),
        fs=fs,
        mats=mats,
        weights=weights,
        uv=np.stack([ii % ns / ns, vv], 1),
        mat_idx=[{1: 1, 3: 2}.get((f[0] % ns) // 6 % 8, 0) for f in fs],
    )

def locks(ctx: Ctx, hair: bpy.types.Material) -> None:
    rng = np.random.default_rng(3)
    for i in range(26):
        a = math.radians(200 * (i / 25) - 10)
        x, y = 0.085 * math.cos(a), 0.02 + 0.085 * math.sin(a)
        ls = 0.88 + 0.1 * rng.random()
        ps = smooth_path(
            [
                (x * 0.55, y * 0.6 + 0.01, 1.70),
                (x * 1.02, y * 1.02, 1.62),
                (x * 1.12, y * 1.15 + 0.01, 1.45),
                (x * 1.3, y * 1.4 + 0.03, 1.15),
                (x * 2.0, y * 1.8 + 0.03, 1.70 - ls),
            ],
            12,
        )
        c = ctx.chain(f"hair.b{i:02d}", "head", ps, stiff=0.06, damp=0.04, grav=0.6, wind=1.3, radius=0.018)
        w = 0.026 * np.interp(np.linspace(0, 1, 30), [0, 0.08, 0.7, 1], [0.6, 1, 0.8, 0.05])
        vs, fs, uv, u = sweep(smooth_path(ps, 30), LENS, w, 0.013, up=(x, y, 0))
        _ = ctx.mesh(f"p_hair{i:02d}", vs, fs, hair, ctx.chain_w(c, u), uv)
    for i in range(9):
        x = -0.066 + 0.0165 * i
        ps = smooth_path(
            [
                (x * 0.45, -0.03, 1.722),
                (x * 0.9, -0.088, 1.685),
                (x * 1.12, -0.108, 1.62),
                (x * 1.2 + 0.004, -0.103, 1.572 + 0.012 * abs(i - 4)),
            ],
            5,
        )
        c = ctx.chain(f"hair.f{i:02d}", "head", ps, stiff=0.45, damp=0.12, grav=0.2, wind=0.5, radius=0.01)
        w = 0.017 * np.interp(np.linspace(0, 1, 16), [0, 0.5, 1], [0.8, 1, 0.04])
        vs, fs, uv, u = sweep(smooth_path(ps, 16), LENS, w, 0.007, up=(0, -1, 0))
        _ = ctx.mesh(f"p_bang{i:02d}", vs, fs, hair, ctx.chain_w(c, u), uv)
