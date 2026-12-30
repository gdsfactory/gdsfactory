import math

import gdsfactory as gf
import numpy as np
import pytest
from gdsfactory.component_functions import _geometry as geometry


@pytest.mark.parametrize(("radius", "angle"), [(0.5, 10), (200, 180), (125, -90)])
def test_arc_array_matches_arc(radius: float, angle: float) -> None:
    samples = geometry.arc_array(radius, angle)
    points = geometry.arc(radius, angle)
    np.testing.assert_array_equal(samples, points)
    assert geometry.path_length(samples) == pytest.approx(
        geometry.path_length(points), rel=1e-12
    )


@pytest.mark.parametrize("turns", [0, 1, 16])
def test_spiral_inductor_chords_and_ports(turns: int) -> None:
    c = gf.components.spiral_inductor(
        turns=turns, tail=25, outer_diameter=800, width=3, pitch=3
    )
    length = 50.0
    for i in range(2 * turns):
        radius = 400 - 3 * i
        chords = geometry.bend_npoints(180, radius) - 1
        length += 2 * chords * radius * math.sin(math.pi / (2 * chords))
    assert c.info["length"] == pytest.approx(length, rel=1e-12)
    assert c.ports["e1"].center == (0, 0)
    assert c.ports["e2"].center == (50 + 6 * turns, 0)
    assert c.ports["e1"].orientation == 180
    assert c.ports["e2"].orientation == 0


@pytest.mark.parametrize("size", [63, 64])
def test_path_length_rejects_extra_coordinates(size: int) -> None:
    with pytest.raises(ValueError):
        geometry.path_length(np.zeros((size, 3)))
