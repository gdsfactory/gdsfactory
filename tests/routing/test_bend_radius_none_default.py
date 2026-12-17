import gdsfactory as gf
import pytest


@gf.cell
def _bend_with_profile_radius(
    radius: float | None = None,
    angle: float = 90,
    cross_section: gf.typings.CrossSectionSpec = "strip",
) -> gf.Component:
    """A bend whose radius defaults to None, meaning the profile's (gdsfactory 9's convention)."""
    return gf.c.bend_euler(
        radius=radius or 10.0, angle=angle, cross_section=cross_section
    )


@pytest.mark.parametrize("router", ["add_fiber_single", "add_fiber_array"])
def test_a_bend_with_a_none_radius_default_is_not_a_sharp_corner(router: str) -> None:
    """A `radius=None` default means "the profile's radius", not a square corner.

    The fiber routers planned such a bend at radius 0 and then asked it for a
    0 um bend, which it rejects.
    """
    component = gf.c.mmi1x2()
    c = getattr(gf.routing, router)(component, bend=_bend_with_profile_radius)
    assert c.ports
