"""One declared bend, used by every router that names none."""

import gdsfactory as gf
import pytest
from gdsfactory.routing.utils import get_default_bend, set_default_bend


@pytest.fixture(autouse=True)
def _clear_declared_bends() -> object:
    """Every test starts and ends with nothing declared."""
    for domain in ("optical", "electrical", "unspecified"):
        set_default_bend(None, domain=domain)
    yield
    for domain in ("optical", "electrical", "unspecified"):
        set_default_bend(None, domain=domain)


def _route_single() -> tuple[object, list[str]]:
    c = gf.Component()
    xs = gf.get_cross_section("strip")
    source = c << gf.components.straight(length=20, cross_section=xs)
    target = c << gf.components.straight(length=20, cross_section=xs)
    target.move((120, 80))
    route = gf.routing.route_single(
        c, source.ports["o2"], target.ports["o1"], cross_section=xs
    )
    return route, [inst.cell.name for inst in route.instances]


def _route_bundle() -> list[str]:
    c = gf.Component()
    xs = gf.get_cross_section("strip")
    source = c << gf.components.straight(length=20, cross_section=xs)
    target = c << gf.components.straight(length=20, cross_section=xs)
    target.move((120, 80))
    (route,) = gf.routing.route_bundle(
        c, [source.ports["o2"]], [target.ports["o1"]], cross_section=xs
    )
    return [inst.cell.name for inst in route.instances]


def _bends(names: list[str]) -> list[str]:
    return [name for name in names if "bend" in name or "wire_corner" in name]


def test_nothing_declared_keeps_the_rule() -> None:
    """With nothing declared the router places gdsfactory's default."""
    assert get_default_bend("optical", gf.get_cross_section("strip")) == "bend_euler"
    assert get_default_bend("electrical", None) == "wire_corner"
    _, names = _route_single()
    assert all("bend_euler" in name for name in _bends(names))


def test_a_declared_bend_is_what_route_single_places() -> None:
    """One call changes the bend `route_single` places."""
    set_default_bend("bend_circular")
    _, names = _route_single()
    assert _bends(names)
    assert all("bend_circular" in name for name in _bends(names))


def test_a_declared_bend_is_what_route_bundle_places() -> None:
    """The same call changes the bend `route_bundle` places."""
    set_default_bend("bend_circular")
    names = _bends(_route_bundle())
    assert names
    assert all("bend_circular" in name for name in names)


def test_a_built_cell_can_be_declared() -> None:
    """The declared value may be a fixed cell, not only a factory name."""
    bend = gf.components.bend_circular(radius=10.0)
    set_default_bend(bend)
    _, names = _route_single()
    assert _bends(names)


def test_an_explicit_bend_still_wins() -> None:
    """A call site's `bend=` overrides the declaration."""
    set_default_bend("bend_euler")
    c = gf.Component()
    xs = gf.get_cross_section("strip")
    source = c << gf.components.straight(length=20, cross_section=xs)
    target = c << gf.components.straight(length=20, cross_section=xs)
    target.move((120, 80))
    route = gf.routing.route_single(
        c,
        source.ports["o2"],
        target.ports["o1"],
        bend=gf.components.bend_circular(radius=10.0),
        cross_section=xs,
    )
    assert all(
        "bend_circular" in name
        for name in _bends([i.cell.name for i in route.instances])
    )


def test_domains_are_independent() -> None:
    """An optical declaration leaves an electrical route's wire corner alone."""
    set_default_bend("bend_circular")
    assert get_default_bend("electrical", gf.get_cross_section("metal_routing")) in (
        "wire_corner",
        "wire_corner_sections",
    )

    c = gf.Component()
    metal = gf.get_cross_section("metal_routing", width=10)
    source = c << gf.components.straight(length=20, cross_section=metal)
    target = c << gf.components.straight(length=20, cross_section=metal)
    target.move((120, 80))
    route = gf.routing.route_single(
        c, source.ports["o2"], target.ports["o1"], cross_section=metal
    )
    assert all(
        "wire_corner" in name for name in _bends([i.cell.name for i in route.instances])
    )


def test_unspecified_covers_a_domain_that_declares_nothing() -> None:
    """`domain="unspecified"` is the fallback for any undeclared domain."""
    set_default_bend("bend_circular", domain="unspecified")
    assert get_default_bend("optical", gf.get_cross_section("strip")) == "bend_circular"


def test_setting_none_restores_the_rule() -> None:
    """A project can hand the decision back to gdsfactory."""
    set_default_bend("bend_circular")
    set_default_bend(None)
    assert get_default_bend("optical", gf.get_cross_section("strip")) == "bend_euler"
    _, names = _route_single()
    assert all("bend_euler" in name for name in _bends(names))
