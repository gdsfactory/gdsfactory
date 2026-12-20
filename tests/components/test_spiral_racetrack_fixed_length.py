"""spiral_racetrack_fixed_length draws the requested length."""

from __future__ import annotations

import warnings

import gdsfactory as gf
import numpy as np
import pytest
from gdsfactory.component_functions.spirals.spiral_heater import _get_min_sbend_size


@pytest.mark.parametrize("dy", [2.0, 5.0, 10.0, -15.0])
def test_min_sbend_size_stops_at_last_compliant_sample(dy: float) -> None:
    xs = gf.cross_section.strip(radius_min=10)
    dx = _get_min_sbend_size((None, dy), xs)
    bend = gf.c.bend_s(size=(dx, dy), npoints=201, cross_section=xs)
    assert bend.info["min_bend_radius"] >= xs.radius_min

    # The next shorter length on the same 100-point grid is too tight.
    step = 0.9 * 2.5 * np.sqrt(xs.radius_min * abs(dy)) / 99
    with pytest.raises(ValueError, match="min_bend_radius"):
        gf.c.bend_s(size=(dx - step, dy), npoints=201, cross_section=xs)


def test_spiral_rejects_an_undersized_inner_bend() -> None:
    # This target used to produce a 3.458 um inner radius on a 3.5 um profile.
    with pytest.raises(ValueError, match="reachable range"):
        gf.c.spiral_racetrack_fixed_length(length=760)


def test_min_sbend_size_with_fixed_run() -> None:
    xs = gf.cross_section.strip(radius_min=8)
    # A large offset fails first, but smaller offsets can still fit.
    dy = _get_min_sbend_size((10, None), xs)
    bend = gf.c.bend_s(size=(10, dy), npoints=201, cross_section=xs)
    assert bend.info["min_bend_radius"] >= xs.radius_min
    assert np.isinf(_get_min_sbend_size((1, None), xs))


def test_min_sbend_size_requires_one_unknown_dimension() -> None:
    for size in ((None, None), (10.0, 2.0)):
        with pytest.raises(ValueError, match="one of the two"):
            _get_min_sbend_size(size, "strip")


def test_min_sbend_size_degenerate_grid() -> None:
    # With zero offset the scan has no positive lengths to sample.
    with np.errstate(invalid="raise", divide="raise"):
        assert np.isinf(_get_min_sbend_size((None, 0), "strip"))


def test_spiral_builds_the_inner_bend_with_its_own_profile() -> None:
    xs = gf.cross_section.strip(radius_min=8)
    c = gf.c.spiral_racetrack_fixed_length(cross_section_s=xs)
    spiral = next(i.cell for i in c.insts if i.cell.function_name == "spiral_racetrack")
    bend = next(i.cell for i in spiral.insts if i.cell.function_name == "bend_s")
    assert bend.ports["o1"].cross_section.radius_min == xs.radius_min
    assert bend.info["min_bend_radius"] >= xs.radius_min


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
def test_spiral_racetrack_fixed_length_extended_range(
    kwargs: dict[str, object],
) -> None:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        c = gf.components.spiral_racetrack_fixed_length(length=1700, **kwargs)
    assert not [w for w in caught if "Routing failed" in str(w.message)]
    assert c.info["length"] == pytest.approx(1700, abs=0.01)
    assert c.area(layer=(1, 0)) / 0.5 == pytest.approx(1700, abs=0.1)
    merged = list(c.get_polygons_points(merge=True).values())[0]
    assert len(merged) == 1
