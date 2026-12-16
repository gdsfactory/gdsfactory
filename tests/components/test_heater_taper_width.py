from collections.abc import Callable

import gdsfactory as gf
import pytest


@gf.cell
def _stack_with_narrow_ports() -> gf.Component:
    """A 10 x 10 um via stack whose ports are 2 um wide, narrower than its body."""
    c = gf.Component()
    c << gf.c.via_stack(size=(10, 10))
    layer = "MTOP"
    for name, center, orientation in (
        ("e1", (-5, 0), 180),
        ("e2", (0, 5), 90),
        ("e3", (5, 0), 0),
        ("e4", (0, -5), 270),
    ):
        c.add_port(
            name,
            center=center,
            width=2,
            orientation=orientation,
            layer=layer,
            port_type="electrical",
        )
    return c


@pytest.mark.parametrize(
    "factory", [gf.c.straight_heater_metal_undercut, gf.c.straight_heater_metal_simple]
)
def test_heater_taper_starts_at_the_via_stack_port_width(
    factory: Callable[..., gf.Component],
) -> None:
    """The taper meets the via stack's port, whatever the stack's size.

    The taper was sized to the stack's height (or a fixed 11 um), so a stack
    whose ports are narrower than its body failed to connect.
    """
    c = factory(via_stack=_stack_with_narrow_ports)
    assert c.ports["l_e1"].width == pytest.approx(2)
