"""`auto_taper` widens a metal route to its ports without naming a taper."""

from __future__ import annotations

import gdsfactory as gf
import pytest


@pytest.mark.parametrize(
    ("sizes", "plain", "tapered"),
    # The areas are gdsfactory 9.51's.
    [((10, 10), 3100, 3100), ((10, 4), 2986, 2956), ((20, 20), 3600, 3700)],
)
def test_each_port_of_another_width_gets_a_taper(
    sizes: tuple[float, float], plain: float, tapered: float
) -> None:
    for auto_taper, area in ((False, plain), (True, tapered)):
        c = gf.Component()
        start, end = (
            c << gf.components.rectangle(size=(size, size), layer="M3")
            for size in sizes
        )
        end.move((200, 100))
        gf.routing.route_bundle_electrical(
            c,
            [start["e3"]],
            [end["e1"]],
            cross_section="metal3",
            auto_taper=auto_taper,
        )
        assert c.area("M3") == pytest.approx(area)


def test_a_width_of_its_own_is_what_the_ports_taper_to() -> None:
    c = gf.Component()
    start = c << gf.components.rectangle(size=(10, 10), layer="M3")
    end = c << gf.components.rectangle(size=(10, 10), layer="M3")
    end.move((200, 0))
    gf.routing.route_bundle_electrical(
        c, [start["e3"]], [end["e1"]], layer="M3", route_width=4, auto_taper=True
    )
    # Two pads, two tapers from 10 to 4 um over 10 um and 170 um of wire.
    assert c.area("M3") == pytest.approx(2 * 100 + 2 * 70 + 170 * 4)


def test_the_flag_reaches_the_pads_of_an_interferometer() -> None:
    plain = gf.components.mzi_pads_center()
    tapered = gf.components.mzi_pads_center(auto_taper=True)
    assert tapered.area("M3") > plain.area("M3")
