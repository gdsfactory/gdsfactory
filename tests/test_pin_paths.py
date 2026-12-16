"""Pin paths carry direction; their stroked polygons alone do not."""

from pathlib import Path

import gdsfactory as gf
import pytest


def test_existing_port_metadata_is_not_duplicated(tmp_path: Path) -> None:
    pins = gf.add_pins.add_pins_siepic_container(gf.c.straight(length=5))
    restored = gf.Component.read(pins.write(tmp_path / "meta.gds"))
    gf.add_ports.add_ports_from_siepic_pins(restored)
    assert [(p.name, p.layer) for p in restored.ports] == [
        ("o1", (1, 0)),
        ("o2", (1, 0)),
    ]


def test_collapsed_path_has_no_orientation() -> None:
    c = gf.Component()
    c.add_path((44, 1), 0.6, [(0, 1), (0, 1)])
    with pytest.raises(ValueError, match="distinct endpoints"):
        gf.add_ports.add_ports_from_siepic_pins(c, pin_layer=(44, 1))


def test_conflicting_marker_is_not_silently_applied() -> None:
    c = gf.Component()
    c.add_port("e1", center=(4, 1), width=0.6, angle=0, layer=(2, 0))
    c.add_path((44, 1), 0.6, [(0, 1), (1, 1)])
    with pytest.raises(ValueError, match="e1"):
        gf.add_ports.add_ports_from_siepic_pins(
            c, pin_layer=(44, 1), port_type="electrical"
        )


@pytest.mark.parametrize("suffix", ["gds", "oas"])
@pytest.mark.parametrize("port_type", ["optical", "electrical"])
def test_pin_paths_can_restore_ports_without_metadata(
    tmp_path: Path, suffix: str, port_type: str
) -> None:
    source = gf.Component()
    pins = gf.Component()
    pin_layer, port_layer = (44, 1), (44, 0)
    for i, angle in enumerate([180, 0, 90, 270, 45]):
        p = source.add_port(
            f"p{i}",
            center=(i * 2, -1),
            width=0.6,
            angle=angle,
            layer=port_layer,
            port_type=port_type,
        )
        gf.add_pins.add_pin_path(pins, p, layer=pin_layer, pin_length=0.2)
    dest = pins.write(tmp_path / f"paths.{suffix}")
    restored = gf.Component.read(dest)
    assert not len(restored.ports)
    assert len(restored.paths(pin_layer)) == 5
    assert len(restored.get_polygons(layer=pin_layer)) == 5
    gf.add_ports.add_ports_from_siepic_pins(
        restored, pin_layer=pin_layer, port_layer=port_layer, port_type=port_type
    )
    assert len(restored.ports) == len(source.ports)
    for actual, expected in zip(restored.ports, source.ports, strict=True):
        assert actual.center == pytest.approx(expected.center)
        assert actual.orientation == pytest.approx(expected.orientation)
        assert actual.width == expected.width
        assert actual.layer == expected.layer
        assert actual.port_type == port_type
        assert actual.domain == port_type
