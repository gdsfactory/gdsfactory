"""`ohms_per_square` records a metal heater's resistance."""

from collections.abc import Callable

import gdsfactory as gf
import pytest

xs = gf.cross_section


@pytest.mark.parametrize("width", [2.5, 5.0])
def test_simple_uses_the_width_drawn_along_the_waveguide(width: float) -> None:
    """Sheet resistance times the squares of the heater, `length / width`."""
    c = gf.c.straight_heater_metal_simple(
        length=320,
        ohms_per_square=10,
        cross_section_waveguide_heater=xs.strip_heater_metal(heater_width=width),
    )
    assert c.info["resistance"] == pytest.approx(10 * 320 / width)


@pytest.mark.parametrize("with_undercut", [True, False])
@pytest.mark.parametrize(
    ("width", "undercut_width"), [(2.5, 2.5), (5.0, 5.0), (5.0, 2.0)]
)
def test_undercut_adds_the_squares_of_each_section(
    width: float, undercut_width: float, with_undercut: bool
) -> None:
    """Eight 30 um undercuts, and no heater on the 1 um `length_straight` ends."""
    c = gf.c.straight_heater_metal_undercut(
        length=320,
        length_straight=1,
        length_undercut=30,
        with_undercut=with_undercut,
        ohms_per_square=10,
        cross_section_waveguide_heater=xs.strip_heater_metal(heater_width=width),
        cross_section_heater_undercut=xs.strip_heater_metal_undercut(
            heater_width=undercut_width
        ),
    )
    undercut = 240 / (undercut_width if with_undercut else width)
    assert c.info["resistance"] == pytest.approx(10 * (78 / width + undercut))


@pytest.mark.parametrize(
    ("factory", "heated"),
    [
        (gf.c.straight_heater_metal_simple, 320),
        (gf.c.straight_heater_metal_undercut, 319.8),
    ],
)
def test_taper_width_does_not_change_the_resistance(
    factory: Callable[..., gf.Component], heated: float
) -> None:
    """`cross_section_heater` only draws the tapers and ports."""
    c = factory(
        length=320, ohms_per_square=10, cross_section_heater=xs.heater_metal(width=5)
    )
    assert c.info["resistance"] == pytest.approx(10 * heated / 2.5)
