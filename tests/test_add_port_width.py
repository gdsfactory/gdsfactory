"""The width and the layer given to `add_port` win over its cross-section."""

from __future__ import annotations

import gdsfactory as gf
import pytest


@pytest.mark.parametrize(
    ("settings", "band"),
    [
        ({}, ((1, 0), -0.25, 0.25)),
        ({"width": 2}, ((1, 0), -1, 1)),
        ({"layer": (2, 0)}, ((2, 0), -0.25, 0.25)),
        ({"width": 2, "layer": (2, 0)}, ((2, 0), -1, 1)),
    ],
)
def test_the_arguments_win_over_the_cross_section(
    settings: dict[str, object], band: tuple[tuple[int, int], float, float]
) -> None:
    c = gf.Component()
    c.add_port("a", center=(1, 2), orientation=180, cross_section="strip", **settings)
    assert c["a"].cross_section.bands() == [band]
