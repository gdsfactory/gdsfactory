"""S-bend sizing on a coarse search grid."""

import gdsfactory as gf
import numpy as np
import pytest
from gdsfactory.component_functions.spirals.spiral_heater import _get_min_sbend_size


@pytest.mark.parametrize("dy", [-15.0, 15.0])
def test_racetrack_uses_the_last_feasible_run(dy: float) -> None:
    xs = gf.cross_section.strip(radius_min=3.5)
    longest = 2.5 * np.sqrt(xs.radius_min * abs(dy))
    runs = np.linspace(longest, 0.1 * longest, 5)
    dx = _get_min_sbend_size((None, dy), xs, num_points=5)
    assert dx == runs[1]
    gf.c.bend_s(size=(dx, dy), npoints=201, cross_section=xs)
    with pytest.raises(ValueError, match="min_bend_radius"):
        gf.c.bend_s(size=(runs[2], dy), npoints=201, cross_section=xs)
