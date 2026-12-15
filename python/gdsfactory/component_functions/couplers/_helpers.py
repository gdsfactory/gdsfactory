"""couplers._helpers: gdsfactory-compatible cells rebuilt with gdsfactory10."""

from typing import Any

import gdsfactory as gf
from gdsfactory.component_functions.bends._helpers import euler_end
from gdsfactory.component_functions.tapers._helpers import core


def snap2(value: Any) -> Any:
    """`value` on a 2 nm grid, so that half of it is on the 1 nm grid
    (gdsfactory9's `snap_to_grid(value, grid_factor=2)`)."""
    return gf.snap.snap_to_grid(value / 2) * 2


def coupler_ring_top(
    gap: float, radius: float, cross_section: gf.cross_section.CrossSectionSpec
) -> Any:
    """The height of `coupler_ring`'s `o2`/`o3` above its bus."""
    _, width = core(cross_section)
    return euler_end(radius=radius)[1] + snap2(gap) + width
