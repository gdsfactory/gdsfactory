from __future__ import annotations

import re

import gdsfactory as gf
import pytest
from gdsfactory.get_netlist import legacy_namer

# SAX and other netlist readers accept only Python identifiers.
_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def test_netlist_simple() -> None:
    c = gf.Component()
    c1 = c << gf.components.straight(length=1, width=2)
    c2 = c << gf.components.straight(length=2, width=2)
    c2.connect("o1", c1.ports["o2"])
    c.add_port("o1", port=c1.ports["o1"])
    c.add_port("o2", port=c2.ports["o2"])
    netlist = c.get_netlist()
    assert len(netlist["instances"]) == 2


def test_netlist_complex() -> None:
    c = gf.components.ring_single()
    netlist = c.get_netlist()
    assert len(netlist["instances"]) == 6, len(netlist["instances"])


def test_get_netlist_cell_array() -> None:
    rows = 3
    component_to_array = gf.components.straight(length=10)
    c = gf.components.array(
        component_to_array,
        column_pitch=100,
        columns=1,
        rows=rows,
        add_ports=True,
    )
    n = c.get_netlist(on_multi_connect="ignore", instance_namer=legacy_namer)
    n_ports_expected = 2 * rows
    assert len(c.ports) == n_ports_expected, (
        f"Expected {n_ports_expected} ports on component. Got {len(c.ports)}"
    )
    assert len(n["instances"]) == 1, (
        f"Expected only one instance for array. Got {len(n['instances'])}"
    )
    inst_name = c.insts[0].name
    assert len(n["ports"]) == n_ports_expected, (
        f"Expected {n_ports_expected} ports in netlist. Got {len(n['ports'])}"
    )
    for ib in range(rows):
        for port in component_to_array.ports:
            expected_port_name = f"{port.name}_{ib + 1}_1"
            expected_lower_port_name = f"{inst_name}<0.{ib}>,{port.name}"
            assert expected_port_name in n["ports"]
            assert n["ports"][expected_port_name] == expected_lower_port_name

    inst = next(iter(n["instances"].values()))
    n_rows = inst["array"]["rows"]
    n_columns = inst["array"]["columns"]
    assert n_rows == rows and n_columns == 1, (
        f"Expected {n_rows=}={rows} and {n_columns=}=1"
    )


def test_get_netlist_cell_array_no_ports() -> None:
    rows = 3
    c = gf.components.array(
        gf.components.straight(length=10),
        columns=1,
        column_pitch=100,
        rows=rows,
        add_ports=False,
    )
    n = c.get_netlist(on_multi_connect="ignore")
    assert len(c.ports) == 0, (
        f"Expected no ports on component with add_ports=False. Got {len(c.ports)}"
    )
    assert len(n["ports"]) == 0, (
        f"Expected no ports in netlist with add_ports=False. Got {len(n['ports'])}"
    )
    assert len(n["instances"]) == 1, (
        f"Expected only one instance for array. Got {len(n['instances'])}"
    )
    inst = next(iter(n["instances"].values()))
    assert inst["array"]["columns"] == 1 and inst["array"]["rows"] == rows


def test_get_netlist_simple() -> None:
    c = gf.Component()
    i1 = c.add_ref(gf.components.straight(), "i1")
    i2 = c.add_ref(gf.components.straight(), "i2")
    i3 = c.add_ref(gf.components.straight(), "i3")
    i2.connect("o2", i1.ports["o1"])
    i3.dmovey(-100)
    netlist = c.get_netlist()
    links = netlist["nets"]
    assert len(links) == 1
    extracted_port_pair = set(links[0].values())
    expected_port_pair = {"i2,o2", "i1,o1"}
    assert extracted_port_pair == expected_port_pair


def test_get_netlist_promoted() -> None:
    c = gf.Component()
    i1 = c.add_ref(gf.components.straight(), "i1")
    i2 = c.add_ref(gf.components.straight(), "i2")
    i3 = c.add_ref(gf.components.straight(), "i3")
    i2.connect("o2", i1.ports["o1"])
    i3.dmovey(-100)
    c.add_port("t1", port=i1.ports["o2"])
    c.add_port("t2", port=i2.ports["o1"])
    c.add_port("t3", port=i3.ports["o1"])
    c.add_port("t4", port=i3.ports["o2"])
    netlist = c.get_netlist()
    links = netlist["nets"]
    ports = netlist["ports"]
    expected_ports = {"t1": "i1,o2", "t2": "i2,o1", "t3": "i3,o1", "t4": "i3,o2"}

    assert len(links) == 1
    assert ports == expected_ports
    extracted_port_pair = set(links[0].values())
    expected_port_pair = {"i2,o2", "i1,o1"}
    assert extracted_port_pair == expected_port_pair
    assert "warnings" not in netlist


def test_get_netlist_close_enough_rotated() -> None:
    c = gf.Component()
    i1 = c.add_ref(gf.components.straight(), "i1")
    i2 = c.add_ref(gf.components.straight(), "i2")
    i2.connect("o2", i1.ports["o1"])
    i2.rotate(angle=0.01)
    netlist = c.get_netlist()
    links = netlist["nets"]
    assert len(links) == 1
    extracted_port_pair = set(links[0].values())
    expected_port_pair = {"i2,o2", "i1,o1"}
    assert extracted_port_pair == expected_port_pair


def test_get_netlist_throws_error_bad_rotation() -> None:
    c = gf.Component()
    i1 = c.add_ref(gf.components.straight(), "i1")
    i2 = c.add_ref(gf.components.straight(), "i2")
    i2.connect("o2", i1.ports["o1"])
    i2.rotate(90)
    with pytest.warns(UserWarning):
        c.get_netlist()


def test_get_netlist_tiny() -> None:
    c = gf.Component()
    cc = gf.components.straight(length=0.002)
    i1 = c.add_ref(cc, "i1")
    i2 = c.add_ref(cc, "i2")
    i3 = c.add_ref(cc, "i3")
    i4 = c.add_ref(cc, "i4")

    i2.connect("o2", i1.ports["o1"])
    i3.connect("o2", i2.ports["o1"])
    i4.connect("o2", i3.ports["o1"])

    netlist = c.get_netlist()
    links = netlist["nets"]
    assert len(links) == 3


def test_get_netlist_rotated() -> None:
    c = gf.Component()
    i1 = c.add_ref(gf.components.straight(), "i1")
    i2 = c.add_ref(gf.components.straight(), "i2")
    i1.rotate(35)
    i2.connect("o2", i1.ports["o1"])

    netlist = c.get_netlist()
    links = netlist["nets"]
    assert len(links) == 1
    extracted_port_pair = set(links[0].values())
    expected_port_pair = {"i2,o2", "i1,o1"}
    assert extracted_port_pair == expected_port_pair


def test_get_netlist_electrical_simple() -> None:
    c = gf.Component()
    i1 = c.add_ref(gf.components.wire_straight(), "i1")
    i2 = c.add_ref(gf.components.wire_straight(), "i2")
    i3 = c.add_ref(gf.components.wire_straight(), "i3")
    i2.connect("e2", i1.ports["e1"])
    i3.dmovey(-100)
    netlist = c.get_netlist()
    links = netlist["nets"]
    assert len(links) == 1
    extracted_port_pair = set(links[0].values())
    expected_port_pair = {"i2,e2", "i1,e1"}
    assert extracted_port_pair == expected_port_pair


def test_get_netlist_electrical_rotated_joint() -> None:
    c = gf.Component()
    i1 = c.add_ref(gf.components.wire_straight(), "i1")
    i2 = c.add_ref(gf.components.wire_straight(), "i2")
    i2.connect("e2", i1.ports["e1"])
    i2.rotate(45)
    netlist = c.get_netlist()
    links = netlist["nets"]
    assert len(links) == 1
    extracted_port_pair = set(links[0].values())
    expected_port_pair = {"i2,e2", "i1,e1"}
    assert extracted_port_pair == expected_port_pair


def test_get_netlist_transformed() -> None:
    rotation_value = 35
    c = gf.Component()
    i1 = c.add_ref(gf.components.straight(), "i1")
    i2 = c.add_ref(gf.components.straight(), "i2")
    i1.rotate(rotation_value)
    i2.connect("o2", i1.ports["o1"])

    # perform the initial sanity checks on the netlist
    netlist = c.get_netlist()
    links = netlist["nets"]
    assert len(links) == 1, len(links)
    extracted_port_pair = set(links[0].values())
    expected_port_pair = {"i2,o2", "i1,o1"}
    assert extracted_port_pair == expected_port_pair


def test_get_netlist_virtual_insts() -> None:
    """Test that virtual instances are included in the netlist."""
    c = gf.Component()
    cross_section = "strip"
    i1 = c.add_ref_off_grid(
        gf.components.straight(length=10, cross_section=cross_section)
    )
    i2 = c.add_ref_off_grid(
        gf.components.straight(length=9, cross_section=cross_section)
    )
    bend = c.add_ref_off_grid(
        gf.components.bend_euler_all_angle(angle=90, cross_section=cross_section),
    )
    bend.connect("o1", i1.ports["o2"])
    i2.connect("o1", bend.ports["o2"])
    c.add_port("o1", port=i1.ports["o1"])
    c.add_port("o2", port=i2.ports["o2"])
    netlist = c.get_netlist()
    assert len(netlist["instances"]) == 3, (
        f"Expected 3 instances in netlist. Got {len(netlist['instances'])}"
    )
    assert len(netlist["nets"]) == 2, (
        f"Expected 2 nets in netlist. Got {len(netlist['nets'])}"
    )
    assert len(netlist["ports"]) == 2, (
        f"Expected 2 ports in netlist. Got {len(netlist['ports'])}"
    )


def test_get_netlist_virtual_cell() -> None:
    """Test that get_netlist works with virtual cells."""
    c = gf.ComponentAllAngle()
    cross_section = "strip"
    i1 = c.add_ref_off_grid(
        gf.components.straight(length=10, cross_section=cross_section)
    )
    i2 = c.add_ref_off_grid(
        gf.components.straight(length=9, cross_section=cross_section)
    )
    bend = c.add_ref_off_grid(
        gf.components.bend_euler_all_angle(angle=33, cross_section=cross_section),
    )
    bend.connect("o1", i1.ports["o2"])
    i2.connect("o1", bend.ports["o2"])
    c.add_port("o1", port=i1.ports["o1"])
    c.add_port("o2", port=i2.ports["o2"])

    netlist = c.get_netlist()
    assert len(netlist["instances"]) == 3, (
        f"Expected 3 instances in netlist. Got {len(netlist['instances'])}"
    )
    assert len(netlist["nets"]) == 2, (
        f"Expected 2 nets in netlist. Got {len(netlist['nets'])}"
    )
    assert len(netlist["ports"]) == 2, (
        f"Expected 2 ports in netlist. Got {len(netlist['ports'])}"
    )


@pytest.mark.parametrize("rotation", [0, 90, 180, 270])
@pytest.mark.parametrize("mirror", [False, True])
def test_get_netlist_array_roundtrip(rotation: int, mirror: bool) -> None:
    """Test that get_netlist -> from_yaml round-trip is idempotent for arrays.

    The array pitch values in the netlist should be in the local (pre-transform)
    frame, so that from_yaml can reconstruct the same component and produce
    the same netlist on re-serialization.
    """
    c1 = gf.Component()
    ref = c1.add_ref(gf.get_component("straight"), rows=8, columns=1, row_pitch=100)
    if mirror:
        ref.dmirror()
    if rotation:
        ref.rotate(rotation)
    n1 = c1.get_netlist()

    c2 = gf.read.from_yaml(n1)
    n2 = c2.get_netlist()

    inst1 = next(iter(n1["instances"].values()))
    inst2 = next(iter(n2["instances"].values()))
    assert inst1["array"] == inst2["array"], (
        f"Array config changed after round-trip with {rotation=}, {mirror=}.\n"
        f"  Before: {inst1['array']}\n"
        f"  After:  {inst2['array']}"
    )

    pl1 = next(iter(n1["placements"].values()))
    pl2 = next(iter(n2["placements"].values()))
    assert pl1 == pl2, (
        f"Placement changed after round-trip with {rotation=}, {mirror=}.\n"
        f"  Before: {pl1}\n"
        f"  After:  {pl2}"
    )


@pytest.mark.parametrize(("columns", "rows"), [(2, 2), (3, 2), (2, 3)])
@pytest.mark.parametrize("rotation", [0, 90, 180, 270])
@pytest.mark.parametrize("mirror", [False, True])
def test_get_netlist_array_element_ports_roundtrip(
    columns: int, rows: int, rotation: int, mirror: bool
) -> None:
    """Array port and connection indices keep their physical element identity."""

    def placed_array(c: gf.Component) -> gf.Instance:
        ref = c.add_ref(
            gf.components.straight(length=10),
            columns=columns,
            rows=rows,
            column_pitch=20,
            row_pitch=30,
            name="array",
        )
        if mirror:
            ref.dmirror()
        ref.rotate(rotation)
        return ref

    c = gf.Component()
    ref = placed_array(c)
    for i in range(columns):
        c.add_port(f"tap_{i}", port=ref.ports["o1", i, 0])
    for j in range(rows):
        c.add_port(f"row_{j}", port=ref.ports["o2", 0, j])
    c.add_port(port=ref.ports["o2", columns - 1, rows - 1])

    netlist = c.get_netlist(on_dangling_port="ignore")
    rebuilt = gf.read.from_yaml(netlist)

    assert sorted(rebuilt.ports.names()) == sorted(c.ports.names())
    for port in c.ports:
        assert rebuilt.ports[port.name].center == pytest.approx(port.center)
        assert rebuilt.ports[port.name].orientation == port.orientation
    rebuilt_netlist = rebuilt.get_netlist(on_dangling_port="ignore")
    assert rebuilt_netlist["ports"] == netlist["ports"]
    assert rebuilt_netlist["instances"]["array"]["array"] == {
        "columns": columns,
        "rows": rows,
        "column_pitch": 20,
        "row_pitch": 30,
    }
    placed, original = rebuilt.insts["array"].dtrans, ref.dtrans
    assert (placed.disp.x, placed.disp.y) == pytest.approx(
        (original.disp.x, original.disp.y)
    )
    assert (placed.angle, placed.mirror) == (original.angle, original.mirror)

    linked = gf.Component()
    element = placed_array(linked).ports["o1", columns - 1, rows - 1]
    linked.add_ref(gf.components.taper(), name="taper").connect("o1", element)
    netlist = linked.get_netlist(on_dangling_port="ignore")
    expected = {f"array<{columns - 1}.{rows - 1}>,o1": "taper,o1"}
    assert netlist["connections"] == expected
    rebuilt = gf.read.from_yaml(netlist)
    assert rebuilt.get_netlist(on_dangling_port="ignore")["connections"] == expected


@pytest.mark.parametrize("rotation", [0, 90])
def test_get_netlist_array_child_port_roundtrip(rotation: int) -> None:
    """A child port promoted off an array keeps its element (1, 1) identity."""
    c = gf.Component()
    ref = c.add_ref(
        gf.components.straight(length=10),
        columns=3,
        rows=2,
        column_pitch=20,
        row_pitch=30,
        name="array",
    )
    ref.rotate(rotation)
    # `ports["o1"]` on an array is its (1, 1) element under the child's name.
    c.add_port("tap", port=ref.ports["o1"])

    netlist = c.get_netlist(on_dangling_port="ignore")
    assert netlist["ports"] == {"tap": "array,o1"}
    rebuilt = gf.read.from_yaml(netlist)
    assert rebuilt.ports["tap"].center == pytest.approx(c.ports["tap"].center)
    assert rebuilt.ports["tap"].orientation == c.ports["tap"].orientation
    assert rebuilt.get_netlist(on_dangling_port="ignore")["ports"] == netlist["ports"]


@pytest.mark.parametrize("angle", [0, 90, 180, 270])
@pytest.mark.parametrize("centered", [False, True])
def test_pad_array_preserves_independent_nets(angle: int, centered: bool) -> None:
    pads = gf.c.pad_array(
        columns=3, rows=2, port_orientation=angle, centered_ports=centered
    )
    links = pads.get_netlist()["ports"]
    assert set(links) == set(pads.ports.names())
    assert len(set(links.values())) == 6
    assert len(pads.get_circuit()["nets"]) == 6
    for row in range(2):
        for col in range(3):
            assert f"<{col}.{row}>," in links[f"e{row + 1}{col + 1}"]


@pytest.mark.parametrize("rotation", [0, 90])
def test_get_netlist_array_name_roundtrip(rotation: int) -> None:
    """Array instance names survive a netlist/YAML round trip."""
    c = gf.Component()
    ref = c.add_ref(
        gf.components.straight(length=10),
        columns=3,
        rows=2,
        column_pitch=20,
        row_pitch=30,
    )
    ref.name = "array"
    ref.rotate(rotation)

    netlist = c.get_netlist(on_dangling_port="ignore")
    rebuilt = gf.read.from_yaml(netlist)

    assert rebuilt.insts["array"].name == "array"
    rebuilt_netlist = rebuilt.get_netlist(on_dangling_port="ignore")
    assert list(rebuilt_netlist["instances"]) == list(netlist["instances"])


@pytest.mark.parametrize("name", ["left bank", "read<west>"])
def test_array_namer_keeps_element_indices(name: str) -> None:
    c = gf.Component()
    array = c.add_ref(gf.components.straight(), name=name, columns=2, column_pitch=30)
    c.add_port("input", port=array.ports["o1", 0, 0])
    c.add_ref(gf.components.taper(), name="tip").connect("o1", array.ports["o2", 1, 0])
    netlist = c.get_netlist(
        instance_namer=lambda inst: "bank" if inst.name == name else inst.name,
        on_dangling_port="ignore",
    )
    assert netlist["ports"] == {"input": "bank<0.0>,o1"}
    assert netlist["connections"] == {"bank<1.0>,o2": "tip,o1"}
    assert netlist["nets"] == ({"p1": "bank<1.0>,o2", "p2": "tip,o1"},)


def test_dangling_ports_distinguish_array_elements() -> None:
    c = gf.Component()
    array = c.add_ref(gf.components.straight(), name="line", rows=2, row_pitch=30)
    c.add_port("a", port=array.ports["o1"])
    c.add_port("b", port=array.ports["o2", 0, 0])
    c.add_port("c", port=array.ports["o1", 0, 1])
    with pytest.raises(ValueError) as error:
        c.get_netlist(on_dangling_port="error")
    assert str(error.value) == "Unconnected ports: ['line<0.1>,o2']"
    c.add_port("d", port=array.ports["o2", 0, 1])
    c.get_netlist(on_dangling_port="error")


def test_unnamed_instance_at_negative_coordinates_is_an_identifier() -> None:
    """A minus in an automatic instance name is written `m`, as cell names do.

    SAX rejects a name that is not a Python identifier, so a routed circuit
    that goes below zero dropped the whole netlist (issue 5294).
    """
    component = gf.Component()
    ref = component << gf.components.straight(length=5)
    ref.move((-1.5, -2))
    component.add_ports(ref.ports)

    names = list(component.get_netlist()["instances"])
    assert names == [ref.name]
    assert _IDENTIFIER.fullmatch(ref.name), ref.name
    assert "-" not in ref.name
    assert ref.name.endswith("_m1500_m2000"), ref.name


def test_unnamed_instance_keeps_positive_coordinates() -> None:
    """A placement in the first quadrant still spells the grid numbers as they are."""
    component = gf.Component()
    ref = component << gf.components.straight(length=5)
    ref.move((1.5, 2))
    assert ref.name.endswith("_1500_2000"), ref.name
    assert _IDENTIFIER.fullmatch(ref.name), ref.name


def test_netlist_placements_are_the_layout_ones() -> None:
    c = gf.Component()
    taper = c << gf.components.taper(length=10, width1=2, width2=1)
    straight = c << gf.components.straight(length=20)
    taper.dmirror()
    taper.rotate(90)
    taper.move((100, 200))
    straight.move((300.5, -50))

    placements = c.get_netlist()["placements"]
    assert placements[taper.name] == {
        "x": 100,
        "y": 200,
        "rotation": 270,
        "mirror": True,
    }
    assert placements[straight.name] == {"x": 300.5, "y": -50}

    same = gf.read.from_yaml(c.get_netlist())
    assert same.bbox == c.bbox
    assert same.get_netlist()["placements"] == placements


def test_dschematic_placements_are_the_layout_ones() -> None:
    c = gf.Component()
    ref = c << gf.components.straight(length=20)
    ref.move((300, -50))
    placement = c.get_dschematic()["placements"][ref.name]
    assert (placement["x"], placement["y"]) == (300, -50)
