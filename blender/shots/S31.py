from __future__ import annotations

from typing import TYPE_CHECKING, Final

from blender.lib.shot import Shot
from blender.shots import page

if TYPE_CHECKING:
    from blender.shots.page import Page

S: Final[Shot] = Shot("S31", 3039, 3083, full=True, spp=96)

def build(shot: Shot) -> Page:
    return page.still(shot)

if __name__ == "__main__":
    S.run(build)
