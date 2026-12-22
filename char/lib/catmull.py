from __future__ import annotations

from collections.abc import Sequence

from common.kinds import F64, Floats, Row

import numpy as np


def smooth_path(p: Floats | Sequence[Row], n: int, closed: bool = False) -> F64:
    """Catmull-Rom resample to n points, uniform arc length."""
    ps = np.asarray(p, float)
    way: list[F64] = []
    m = len(ps)
    for i in range(m if closed else m - 1):
        p0, p1, p2, p3 = (
            (ps[(i - 1) % m], ps[i % m], ps[(i + 1) % m], ps[(i + 2) % m])
            if closed
            else (ps[max(i - 1, 0)], ps[i], ps[i + 1], ps[min(i + 2, m - 1)])
        )
        for u in np.linspace(0, 1, 24, endpoint=False):
            way.append(
                0.5
                * (
                    (2 * p1)
                    + (-p0 + p2) * u
                    + (2 * p0 - 5 * p1 + 4 * p2 - p3) * u * u
                    + (-p0 + 3 * p1 - 3 * p2 + p3) * u**3
                )
            )
    way.append(ps[0] if closed else ps[-1])
    qs = np.array(way)
    d = np.concatenate([np.zeros(1), np.cumsum(np.linalg.norm(np.diff(qs, axis=0), axis=1))])
    s = np.linspace(0, float(d[-1]), n)
    return np.stack([np.interp(s, d, qs[:, k]) for k in range(3)], 1)
