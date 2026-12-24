"""The port of a grating coupler to the fibre says so in its type."""

from __future__ import annotations

import gdsfactory as gf
import pytest


@pytest.mark.parametrize("polarization", ["te", "tm"])
@pytest.mark.parametrize(
    "name",
    [
        "grating_coupler_dual_pol",
        "grating_coupler_elliptical",
        "grating_coupler_elliptical_arbitrary",
        "grating_coupler_elliptical_trenches",
        "grating_coupler_rectangular",
        "grating_coupler_rectangular_arbitrary",
    ],
)
def test_the_fiber_port_has_the_type_of_its_polarization(
    name: str, polarization: str
) -> None:
    c = gf.get_component(name, polarization=polarization)
    fiber = c.ports.filter(port_type=f"vertical_{polarization}")
    assert len(fiber) == 1
    assert "o1" not in fiber.names()


@pytest.mark.parametrize(
    "name",
    ["grating_coupler_elliptical_lumerical", "grating_coupler_elliptical_uniform"],
)
def test_a_coupler_without_a_polarization_is_te(name: str) -> None:
    c = gf.get_component(name)
    assert c.ports.filter(port_type="vertical_te").names() == ["o2"]


def test_a_fiber_array_leaves_the_fiber_port_of_the_device_alone() -> None:
    c = gf.Component()
    c.add_ports((c << gf.components.grating_coupler_elliptical()).ports)
    array = gf.routing.add_fiber_array(c, with_loopback=False)
    # One coupler for `o1` and none for `o2`, which already is a fibre port.
    couplers = [ref for ref in array.insts if "grating_coupler" in ref.cell.name]
    assert len(couplers) == 1
