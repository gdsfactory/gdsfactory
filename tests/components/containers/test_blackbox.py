"""`blackbox` and `Component.to_blackbox`: the interface without the inside."""

from pathlib import Path

import gdsfactory as gf
import pytest

DEVICES = ["mmi1x2", "mzi", "pad", "ring_single", "straight_heater_metal"]


def _ports(component: gf.Component) -> list[tuple[object, ...]]:
    return [
        (
            port.name,
            port.center,
            port.orientation,
            port.width,
            port.layer,
            port.cross_section,
            port.port_type,
            port.domain,
            port.mirror,
            port.info,
        )
        for port in component.ports
    ]


def _pins(component: gf.Component) -> list[tuple[str, list[str]]]:
    return [(pin.name, [port.name for port in pin.ports]) for pin in component.pins]


def _snapshot(component: gf.Component) -> tuple[object, ...]:
    return (
        component.name,
        component.get_polygons(by="tuple"),
        component.called_cells(),
        dict(component.settings),
        _ports(component),
        _pins(component),
    )


@pytest.mark.parametrize("name", DEVICES)
@pytest.mark.parametrize("method", [True, False], ids=["method", "cell"])
def test_blackbox_keeps_the_interface(name: str, method: bool) -> None:
    device = gf.get_component(name)
    before = _snapshot(device)
    outline = (
        device.to_blackbox() if method else gf.components.blackbox(component=device)
    )

    assert outline.bbox == device.bbox
    assert _ports(outline) == _ports(device)
    assert _pins(outline) == _pins(device)

    floorplan = gf.get_layer_tuple("FLOORPLAN")
    assert list(outline.layers) == [floorplan]
    assert len(outline.polygons(floorplan)) == 1
    assert outline.area(floorplan) == pytest.approx(device.xsize * device.ysize)
    assert outline.called_cells() == []
    assert outline.labels() == []
    assert _snapshot(device) == before


def test_blackbox_layer() -> None:
    device = gf.components.mmi1x2()
    assert list(device.to_blackbox(layer=(99, 1)).layers) == [(99, 1)]
    assert list(gf.components.blackbox("mmi1x2", layer="WG").layers) == [(1, 0)]


def test_blackbox_leaves_out_labels_and_info() -> None:
    device = gf.Component("device")
    device << gf.components.straight(length=10)
    device.add_polygon([(0, -3), (4, -3), (4, 5)], layer=(2, 0))
    device.add_label(layer=(1, 0), x=1, y=1, text="secret")
    device.info["finesse"] = 100

    outline = device.to_blackbox()
    assert outline.bbox == device.bbox == ((0, -3), (10, 5))
    assert outline.labels() == []
    assert dict(outline.info) == {}


@pytest.mark.parametrize("nested", [False, True])
def test_to_blackbox_hides_the_recipe_in_a_written_file(
    tmp_path: Path, nested: bool
) -> None:
    """The file must not name the device or its parameters, metadata included."""
    device = gf.components.mzi(delta_length=13.7)
    outline = device.to_blackbox()
    assert dict(outline.settings) == {}
    if nested:
        parent = gf.Component("chip")
        with pytest.warns(gf.GdsfDivergenceWarning, match="anonymous"):
            parent << outline
        outline = parent

    data = outline.write_gds(tmp_path / "outline.gds").read_bytes()
    for word in (b"mzi", b"mmi", b"bend", b"delta_length", b"13.7"):
        assert word not in data

    read = gf.Component.read(tmp_path / "outline.gds")
    assert read.bbox == device.bbox
    if not nested:
        assert [port.name for port in read.ports] == [p.name for p in device.ports]


def test_blackbox_routes_like_the_device() -> None:
    """The kept cross-sections let a router connect without being told them."""
    routes = []
    for device in (
        gf.components.mmi1x2(),
        gf.components.blackbox(component="mmi1x2"),
    ):
        c = gf.Component()
        left = c << device
        right = c << device
        right.move((120, 60))
        route = gf.routing.route_single(
            c, left.ports["o2"], right.ports["o1"], cross_section="strip"
        )
        routes.append(route.length)
    assert routes[0] == routes[1]


def test_blackbox_needs_an_area() -> None:
    with pytest.raises(ValueError, match="'empty' has no area to outline"):
        gf.Component("empty").to_blackbox()
