from __future__ import annotations

import gdsfactory as gf
import pytest
from pytest_regressions.data_regression import DataRegressionFixture


def test_get_ports_sort_clockwise() -> None:
    """Test that the ports are sorted clockwise.

    .. code::

            3   4
            |___|_
        2 -|      |- 5
           |      |
        1 -|______|- 6
            |   |
            8   7
    """
    c = gf.Component()
    nxn = gf.components.nxn(west=2, north=2, east=2, south=2)
    ref = c << nxn
    p = gf.port.get_ports_list(ref, sort_ports=True, clockwise=True)
    p1 = p[0]
    p8 = p[-1]

    assert p1.name == "o1", p1.name
    assert p1.orientation == 180, p1.orientation
    assert p8.name == "o8", p8.name
    assert p8.orientation == 270, p8.orientation


def test_get_ports_sort_counter_clockwise() -> None:
    """Test that the ports are sorted counter clockwise.

    .. code::

            4   3
            |___|_
        5 -|      |- 2
           |      |
        6 -|______|- 1
            |   |
            7   8

    """
    c = gf.Component()
    nxn = gf.components.nxn(west=2, north=2, east=2, south=2)
    ref = c << nxn
    p = gf.port.get_ports_list(ref, sort_ports=True, clockwise=False)
    p1 = p[0]
    p8 = p[-1]
    assert p1.name == "o6", p1.name
    assert p1.orientation == 0, p1.orientation
    assert p8.name == "o7", p8.name
    assert p8.orientation == 270, p8.orientation


def test_get_ports_facing_takes_a_dict() -> None:
    ports = {port.name: port for port in gf.components.mmi1x2().ports}
    facing = gf.port.get_ports_facing(ports, direction="E")
    assert [port.name for port in facing] == ["o2", "o3"]


def test_map_ports_layer_to_orientation() -> None:
    c = gf.Component()
    nxn = gf.components.nxn(west=2, north=2, east=2, south=2)
    ref = c << nxn
    ports = {p.name: p for p in ref.ports if p.name is not None}
    ports_map = gf.port.map_ports_layer_to_orientation(ports)
    assert ports_map == {
        "1_0_E0": "o6",
        "1_0_E1": "o5",
        "1_0_N0": "o3",
        "1_0_N1": "o4",
        "1_0_S0": "o8",
        "1_0_S1": "o7",
        "1_0_W0": "o1",
        "1_0_W1": "o2",
    }


@pytest.mark.parametrize("port_type", ["electrical", "optical", "placement"])
def test_rename_ports(port_type: str, data_regression: DataRegressionFixture) -> None:
    c = gf.components.nxn(port_type=port_type)
    data_regression.check(c.to_dict())


def test_port() -> None:
    p = gf.Port(name="foo", orientation=359, center=(0, 0), width=5, layer=0)
    assert p.orientation == 359


def test_select_ports_layer() -> None:
    ports = [
        gf.Port(
            name="p1", center=(0, 0), width=1, orientation=0, layer=gf.get_layer((1, 0))
        ),
        gf.Port(
            name="p2", center=(1, 0), width=1, orientation=0, layer=gf.get_layer((2, 0))
        ),
    ]

    selected = gf.port.select_ports(ports, layer=(1, 0))

    assert [port.name for port in selected] == ["p1"]


def test_select_ports_layers_excluded() -> None:
    ports = [
        gf.Port(
            name="p1", center=(0, 0), width=1, orientation=0, layer=gf.get_layer((1, 0))
        ),
        gf.Port(
            name="p2", center=(1, 0), width=1, orientation=0, layer=gf.get_layer((2, 0))
        ),
        gf.Port(
            name="p3", center=(2, 0), width=1, orientation=0, layer=gf.get_layer((3, 0))
        ),
    ]

    selected = gf.port.select_ports(ports, layers_excluded=[(2, 0), (3, 0)])

    assert [port.name for port in selected] == ["p1"]


def test_auto_rename_ports_separates_port_types() -> None:
    """Optical ports become `o1`..., electrical `e1`..., each numbered on its own.

    A port of another type keeps its name, as gdsfactory's per-type selection does,
    and the original component is untouched (a renamer returns a copy).
    """
    c = gf.Component()
    c.add_port("a", center=(0, 0), orientation=180, width=1, layer=(1, 0))
    c.add_port(
        "b",
        center=(10, 0),
        orientation=0,
        width=1,
        layer=(2, 0),
        port_type="electrical",
    )
    c.add_port(
        "c",
        center=(10, 10),
        orientation=90,
        width=1,
        layer=(2, 0),
        port_type="electrical",
    )
    c.add_port(
        "v",
        center=(5, 5),
        orientation=90,
        width=1,
        layer=(3, 0),
        port_type="vertical_te",
    )
    renamed = gf.port.auto_rename_ports(c)
    assert sorted((p.name, p.port_type) for p in renamed.ports) == [
        ("e1", "electrical"),
        ("e2", "electrical"),
        ("o1", "unspecified"),
        ("v", "vertical_te"),
    ]
    assert [p.name for p in c.ports] == ["a", "b", "c", "v"]


def test_ports_of_a_reference_stay_where_they_were_taken() -> None:
    c = gf.Component()
    ref = c.add_ref(gf.components.straight(length=10), columns=2, column_pitch=20)
    ports = ref.ports
    ref.move((5, 1))
    assert ports["o2"].center == ports[1].center == (10, 0)
    assert [port.center for port in ports] == [(0, 0), (10, 0), (20, 0), (30, 0)]
    assert ref["o2"].center == ref.ports[-3].center == (15, 1)
