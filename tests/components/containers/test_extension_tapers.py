"""Extension width changes should not move the route to the default strip."""

import gdsfactory as gf
import pytest


@pytest.mark.parametrize("explicit", [False, True])
def test_metal_extension_uses_the_registered_electrical_taper(explicit: bool) -> None:
    source = gf.c.wire_straight(length=14, width=2)
    wire = gf.c.wire_straight(length=10) if explicit else None
    c = gf.c.extend_ports(
        component=source,
        port_type="electrical",
        length=10,
        extension=wire,
        cross_section=None if explicit else "metal_routing",
    )
    assert c.area((49, 0)) == pytest.approx(14 * 2 + 2 * (10 * 6 + 10 * 10))
    assert c.area((1, 0)) == 0
    assert c["e1"].center == (-20, 0)
    assert c["e2"].center == (34, 0)
    assert c["e2"].width == 10
    assert c["e2"].domain == "electrical"
    assert sum(i.cell.name.startswith("taper_electrical") for i in c.insts) == 2


def test_extension_width_taper_follows_custom_layer() -> None:
    xs = gf.cross_section.cross_section(layer=(72, 1), width=2, domain="optical")
    c = gf.c.extend_ports(
        component=gf.c.straight(length=14, cross_section=xs),
        length=10,
        port_names=("o2",),
        cross_section=gf.cross_section.with_width(xs, 0.5),
    )
    assert c.area((72, 1)) == pytest.approx(14 * 2 + 10 * 1.25 + 10 * 0.5)
    assert c.area((1, 0)) == 0
    assert c["o2"].center == (34, 0)


def test_auto_taper_does_not_hide_a_rounded_width_mismatch() -> None:
    # The linear taper snaps its output to an even number of database units.
    xs = gf.CrossSection("odd", [((1, 0), -0.25, 0.251)], domain="optical")
    source = gf.c.straight(width=2)
    with pytest.raises(ValueError, match="no matching width transition"):
        gf.c.extend_ports(component=source, cross_section=xs)
    direct = gf.c.extend_ports(
        component=source, cross_section=xs, allow_width_mismatch=True
    )
    assert direct["o2"].width == 0.501
    assert direct["o2"].center == (15, 0)
