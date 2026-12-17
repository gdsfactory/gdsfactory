"""The heater tapers start at the via stack ports they meet."""

from collections.abc import Callable

import gdsfactory as gf
import pytest


def _with_ports(
    component: gf.Component,
    names: tuple[str, str, str, str],
    widths: tuple[float, float, float, float],
) -> gf.Component:
    """Give a 10 x 10 um via stack one port per side, the caller's names and widths."""
    sides = ((5, 0), (0, 5), (-5, 0), (0, -5))
    orientations = (0, 90, 180, 270)
    for name, center, orientation, width in zip(
        names, sides, orientations, widths, strict=True
    ):
        component.add_port(
            name=name,
            center=center,
            width=width,
            orientation=orientation,
            layer="MTOP",
            port_type="electrical",
        )
    return component


@gf.cell
def _narrow_stack() -> gf.Component:
    """A stack whose ports are 2 um wide, narrower than its body."""
    c = gf.Component()
    c << gf.c.via_stack(size=(10, 10))
    return _with_ports(c, ("e1", "e2", "e3", "e4"), (2, 2, 2, 2))


@gf.cell
def _uneven_stack() -> gf.Component:
    """A stack whose two taper-facing ports differ: `e3` is 2 um, `e1` is 4 um."""
    c = gf.Component()
    c << gf.c.via_stack(size=(10, 10))
    return _with_ports(c, ("e1", "e2", "e3", "e4"), (4, 2, 2, 2))


@gf.cell
def _side_named_stack() -> gf.Component:
    """A caller's stack, its ports named as the caller chooses."""
    c = gf.Component()
    c << gf.c.via_stack(size=(10, 10))
    return _with_ports(c, ("p1", "p2", "p3", "p4"), (2, 2, 2, 2))


def _taper_width1s(component: gf.Component) -> set[float]:
    """The width each heater taper starts at.

    `straight_heater_metal_simple` keeps its tapers, so their settings are read;
    `straight_heater_metal_undercut` flattens, so the width is measured where
    the taper shape meets its via stack port.
    """
    widths = {
        inst.cell.settings["width1"]
        for inst in component.insts
        if inst.cell.function_name == "taper"
    }
    if widths:
        return widths
    heater = gf.get_cross_section("heater_metal").layer
    assert heater is not None, "heater_metal draws on a layer"
    polygons = component.get_polygons(by="tuple")
    measured = set()
    for name in ("l_e3", "r_e1"):
        x = component.ports[name].x
        ys = [
            y for polygon in polygons[heater] for px, y in polygon if abs(px - x) < 1e-3
        ]
        measured.add(round(max(ys) - min(ys), 6))
    return measured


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
    c = factory(via_stack=_narrow_stack)
    assert c.ports["l_e1"].width == pytest.approx(2)


@pytest.mark.parametrize(
    "factory", [gf.c.straight_heater_metal_undercut, gf.c.straight_heater_metal_simple]
)
def test_each_taper_starts_at_the_port_it_meets(
    factory: Callable[..., gf.Component],
) -> None:
    """Two ends, two widths: each taper takes the width of the port it joins.

    Both tapers took one width, so a stack whose two ports differ drew one of
    them to a width its port does not have.
    """
    c = factory(via_stack=_uneven_stack)
    assert _taper_width1s(c) == {2.0, 4.0}


def test_the_no_taper_path_reads_no_via_stack_port() -> None:
    """With no taper there is nothing to meet, so the stack's port names are the caller's.

    `straight_heater_metal_simple` read `e1` before it knew whether it would
    draw a taper, and a stack naming its ports otherwise failed to build.
    """
    c = gf.c.straight_heater_metal_simple(
        via_stack=_side_named_stack, heater_taper_length=0
    )
    assert "l_p3" in c.ports
    assert "r_p1" in c.ports
