from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import final


@final
@dataclass(frozen=True, slots=True)
class Gain:
    """Factors on what the chains of hair and cloth are made of (dyn.py); 1 changes nothing."""

    stiff: float = 1.0
    bend: float = 1.0
    damp: float = 1.0
    grav: float = 1.0
    wind: float = 1.0
    visc: float = 1.0
    carry: float = 1.0
    cohesion: float = 1.0
    flutter: float = 1.0
    swing: float = 1.0

# beginning of the names of some chains -> what is changed on them ("" = on all)
type Gains = Mapping[str, Gain]
