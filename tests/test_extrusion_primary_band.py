"""A port mapping indexes physical bands, not an assumed core at zero."""

import gdsfactory as gf

CORE = (70, 1)
CLAD = (71, 1)


def _stack() -> gf.CrossSection:
    return gf.CrossSection(
        "stack",
        [(CLAD, -2, 2), (CORE, -0.25, 0.25)],
        core_bands=[1],
        radius_min=12,
        domain="optical",
    )


def test_port_map_uses_actual_band_indices() -> None:
    xs = _stack()
    c = gf.path.straight(10).extrude(xs, ports={0: ("a", "b"), 1: ("in", "out")})
    assert c["a"].cross_section.layer == CLAD
    assert c["b"].width == 4
    assert c["in"].cross_section == xs
    assert c["out"].domain == "optical"


def test_callable_width_sweeps_the_designated_core() -> None:
    c = gf.path.straight(10, npoints=3).extrude(
        _stack(), width_function=lambda t: 0.5 + t
    )
    assert c.area(layer=CORE) == 10
    assert c.area(layer=CLAD) == 40
    assert c["o1"].cross_section == _stack()
    end = c["o2"].cross_section
    assert end.core_bands == [1]
    assert end.radius_min == 12
    assert end.layer == CORE
    assert end.width == 1.5


def test_core_offset_and_explicit_auxiliary_width() -> None:
    c = gf.path.straight(10, npoints=3).extrude(
        _stack(),
        width_function={0: lambda t: 4 + 2 * t},
        offset_function=lambda t: t,
    )
    assert c.area(layer=CLAD) == 50
    assert c["o2"].cross_section.bands() == [
        (CLAD, -3.0, 3.0),
        (CORE, 0.75, 1.25),
    ]
    assert c["o2"].cross_section.layer == CORE
