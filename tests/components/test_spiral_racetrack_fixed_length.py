"""spiral_racetrack_fixed_length draws the requested length."""

from __future__ import annotations

import warnings

import pytest

import gdsfactory as gf

FIXED_LENGTH = "https://github.com/gdsfactory/gdsfactory/issues/FIXED_LENGTH"


@pytest.mark.parametrize(
    "length",
    [
        800,
        1000,
        1400,
        pytest.param(1500, marks=pytest.mark.xfail(reason=FIXED_LENGTH, strict=True)),
        pytest.param(1700, marks=pytest.mark.xfail(reason=FIXED_LENGTH, strict=True)),
    ],
)
def test_spiral_racetrack_fixed_length(length: float) -> None:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        c = gf.components.spiral_racetrack_fixed_length(length=length)
    assert not [w for w in caught if "Routing failed" in str(w.message)]
    assert c.info["length"] == pytest.approx(length, abs=0.01)


@pytest.mark.parametrize("length", [500, 2000])
def test_spiral_racetrack_fixed_length_out_of_range(length: float) -> None:
    with pytest.raises(ValueError):
        gf.components.spiral_racetrack_fixed_length(length=length)
