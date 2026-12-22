"""spiral reports the length of the waveguide it draws."""

from __future__ import annotations

import gdsfactory as gf
import pytest


@pytest.mark.parametrize("bend", ["bend_euler", "bend_circular"])
@pytest.mark.parametrize(
    ("length", "spacing", "n_loops"),
    [(100, 3, 0), (100, 3, 2), (100, 3, 6), (0, 3, 6), (250, 5, 8)],
)
def test_spiral_length_matches_the_drawn_waveguide(
    length: float, spacing: float, n_loops: int, bend: str
) -> None:
    c = gf.c.spiral(length=length, spacing=spacing, n_loops=n_loops, bend=bend)
    drawn = c.area("WG") / c.ports["o1"].width
    assert c.info["length"] == pytest.approx(drawn, rel=1e-4)
