"""spiral_racetrack_fixed_length draws the requested length."""

from __future__ import annotations

import warnings
from typing import Any

import pytest

import gdsfactory as gf


@pytest.mark.parametrize("length", [800, 1000, 1400, 1500])
def test_spiral_racetrack_fixed_length(length: float) -> None:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        c = gf.components.spiral_racetrack_fixed_length(length=length)
    assert not [w for w in caught if "Routing failed" in str(w.message)]
    assert c.info["length"] == pytest.approx(length, abs=0.01)
    assert c.area(layer=(1, 0)) / 0.5 == pytest.approx(length, abs=0.1)
    merged = list(c.get_polygons_points(merge=True).values())[0]
    assert len(merged) == 1
    assert c.ports["o1"].y == pytest.approx(c.ports["o2"].y, abs=1e-6)


@pytest.mark.parametrize("length", [500, 1700, 2000])
def test_spiral_racetrack_fixed_length_out_of_range(length: float) -> None:
    with pytest.raises(ValueError, match="reachable range"):
        gf.components.spiral_racetrack_fixed_length(length=length)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"n_straight_sections": 10},
        {"in_out_port_spacing": 180.0},
    ],
)
def test_spiral_racetrack_fixed_length_extended_range(kwargs: dict[str, Any]) -> None:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        c = gf.components.spiral_racetrack_fixed_length(length=1700, **kwargs)
    assert not [w for w in caught if "Routing failed" in str(w.message)]
    assert c.info["length"] == pytest.approx(1700, abs=0.01)
    assert c.area(layer=(1, 0)) / 0.5 == pytest.approx(1700, abs=0.1)
    merged = list(c.get_polygons_points(merge=True).values())[0]
    assert len(merged) == 1
