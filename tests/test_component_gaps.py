"""Regression tests for component parameters gdsfactory10 once refused.

These live in their own module: `test_gdsf.py` declares helper cells named
after library cells (its `bend_euler`), and the store's closest-to-caller
resolution would make a component that resolves `bend_euler` by short name pick
that helper up. Nothing here declares a colliding cell name.
"""

import os
import tempfile

import gdsfactory as gf


def test_mirror_grating_coupler_and_variable_straight_widths() -> None:
    """`mirror_grating_coupler` and `straight_widths` build, not raise."""
    store = os.path.join(tempfile.mkdtemp(), "ports.gdsf")
    gf.open_store(store)

    plain = gf.components.grating_coupler_array(mirror_grating_coupler=False)
    mirrored = gf.components.grating_coupler_array(mirror_grating_coupler=True)
    # The mirror flips the grating coupler's port (and its geometry).
    assert round(plain.ports["o0"].orientation) % 360 == 90
    assert round(mirrored.ports["o0"].orientation) % 360 == 270
    assert mirrored.bbox() != plain.bbox()

    meander = gf.components.straight_heater_meander(
        n=None, straight_widths=[0.5, 0.6, 0.7]
    )
    assert {"o1", "o2"} <= set(meander.ports.names())


def test_auto_taper_reads_the_pdk_layer_taper() -> None:
    """A metal width change takes the generic PDK's registered
    `taper_electrical`, not the optical `taper`."""
    from gdsfactory.routing.auto_taper import add_auto_tapers

    store = os.path.join(tempfile.mkdtemp(), "tapers.gdsf")
    gf.open_store(store)
    route = gf.get_cross_section("metal3")
    layer, _, _ = route.bands()[0]
    component = gf.Component("wide_metal")
    component.add_rectangle(layer, 0, 0, 20, 2.0)
    component.add_port(
        "e1",
        20,
        0,
        0,
        gf.CrossSection("wide", [(layer, -1.0, 1.0)]),
        port_type="electrical",
    )
    add_auto_tapers(component, list(component.ports), route)
    assert any("taper_electrical" in inst.cell.name for inst in component.insts), (
        [inst.cell.name for inst in component.insts]
    )


def test_a_degenerate_path_sweeps_to_nothing() -> None:
    """A 2-point bend is a zero-length path, so `sweep` draws no geometry and
    keeps its two ports, as gdsfactory's `extrude` does, instead of dividing by
    the zero `sin_half` of the 180-degree turn a float-ULP junction reads as —
    and instead of storing the zero-area sliver the collapsed path offsets into.

    The parity check found the crash: `bend_s_offset(offset=25.407, npoints=2)`
    raised `IndexError`, then `ZeroDivisionError`, where the pinned gdsfactory
    returns an empty component with its two ports at the path's end. It then
    found the sliver: `bend_s_offset(offset=54.336, npoints=2)` swept one
    zero-width polygon where gdsfactory9 has none.
    """
    store = os.path.join(tempfile.mkdtemp(), "degenerate.gdsf")
    gf.open_store(store)

    for kwargs in ({"offset": 25.407, "npoints": 2}, {"offset": 26.5, "npoints": 1}):
        component = gf.components.bend_s_offset(**kwargs)
        assert len(component.get_polygons()) == 0, kwargs
        assert set(component.ports.names()) >= {"o1", "o2"}, kwargs

    # Its middle straight does not rescue it: a 2-point path is still the same
    # two distinct points, so gdsfactory9 draws nothing here either (checked
    # against the oracle), and a normal S-bend is unchanged.
    assert len(gf.components.bend_s_offset(offset=40.0, npoints=2).get_polygons()) == 0
    assert len(gf.components.bend_s_offset(offset=40.0).get_polygons()) == 1


def test_straight_array_keeps_the_reference_port_order() -> None:
    """`straight_array` names its ports clockwise but **adds** them straight by
    straight, as gdsfactory does.

    A `Ports` view iterates in insertion order, and `route_fiber_array` pairs
    its fanned-out fibers with the routed component's ports in exactly that
    order, so re-adding in the naming order renumbers `grating_coupler_tree`'s
    grating ports away from gdsfactory9's (its `identical` parity check is what
    caught it). The names themselves must still follow the clockwise
    convention: `o1` bottom-left, up the west side, down the east side.
    """
    store = os.path.join(tempfile.mkdtemp(), "straight_array.gdsf")
    gf.open_store(store)

    component = gf.components.straight_array(n=4, spacing=4.0)
    assert [port.name for port in component.ports] == [
        "o1",
        "o8",
        "o2",
        "o7",
        "o3",
        "o6",
        "o4",
        "o5",
    ]

    by_name = {port.name: (port.x, port.y) for port in component.ports}
    assert by_name["o1"] == (0.0, 0.0)
    # `o2` is the next one up the west side, `o5` the top of the east side.
    assert by_name["o2"] == (0.0, 4.5)
    assert by_name["o5"] == (10.0, 13.5)


if __name__ == "__main__":
    test_mirror_grating_coupler_and_variable_straight_widths()
    test_auto_taper_reads_the_pdk_layer_taper()
    test_a_degenerate_path_sweeps_to_nothing()
    test_straight_array_keeps_the_reference_port_order()
