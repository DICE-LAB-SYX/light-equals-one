from __future__ import annotations

import math

from common.kinds import F64

from numba import njit


@njit(cache=True, fastmath=True)
def trails(im: F64, xs: F64, ys: F64, power: F64, rad: F64, col: F64, head: F64) -> None:
    """light of moving points: xs,ys (stars, places along the way), soft dot of size rad, strength along the tail
    from head"""
    h, w = im.shape[:2]
    m = xs.shape[1]
    for i in range(len(power)):
        s = rad[i]
        k = int(s * 2.2 + 1.5)
        g = -0.5 / (s * s)
        way = 0.0
        for j in range(m - 1):
            way += math.hypot(xs[i, j + 1] - xs[i, j], ys[i, j + 1] - ys[i, j])
        st = max(1, int(way / (0.75 * max(s, 0.7))) + 1)
        nn = 1.0 / (2 * math.pi * s * s)
        for q in range(st):
            a = (q + 0.5) / st * (m - 1)
            j = int(a)
            u = a - j
            x: float = xs[i, j] * (1 - u) + xs[i, j + 1] * u
            y: float = ys[i, j] * (1 - u) + ys[i, j + 1] * u
            light = power[i] * nn / st * head[min(int((q + 0.5) / st * len(head)), len(head) - 1)]
            if x < -k or y < -k or x > w + k or y > h + k:
                continue
            xi, yi = math.floor(x), math.floor(y)
            for v in range(max(0, yi - k), min(h, yi + k + 1)):
                for z in range(max(0, xi - k), min(w, xi + k + 1)):
                    e = math.exp(g * ((z + 0.5 - x) ** 2 + (v + 0.5 - y) ** 2)) * light
                    if e > 1e-6:
                        im[v, z, 0] += e * col[i, 0]
                        im[v, z, 1] += e * col[i, 1]
                        im[v, z, 2] += e * col[i, 2]
