"""Instance labels for explicitly named references and array-element connects.

Expected values come from gdsfactory 9.51 run on the same layouts, except
where a test says the behaviour is a recorded divergence.
"""

from __future__ import annotations

import gdsfactory as gf
import pytest
from gdsfactory.read.from_yaml import from_yaml, make_connection, sample_mmis
from gdsfactory.technology import LayerMap

LABEL_INSTANCE = (206, 0)


def _labels(component: gf.Component) -> list[tuple[str, float, float]]:
    return sorted(
        (text, round(x, 3), round(y, 3))
        for text, x, y, layer, datatype in component.labels()
        if (layer, datatype) == LABEL_INSTANCE
    )


def _center(port: gf.Port) -> tuple[float, float]:
    return tuple(round(v, 3) for v in port.center)


def test_cell_labels_explicitly_named_references_only() -> None:
    @gf.cell
    def two_refs() -> gf.Component:
        c = gf.Component()
        c.add_ref(gf.components.straight(length=10), name="named")
        unnamed = c.add_ref(gf.components.straight(length=10))
        unnamed.dmove((0, 20))
        return c

    c = two_refs()
    named, unnamed = list(c.insts)
    assert named.explicit_name == "named"
    assert unnamed.explicit_name is None
    assert _labels(c) == [("named", 5.0, 0.0)]


def _named_square() -> gf.Component:
    square = gf.Component()
    square.add_polygon([(0, 0), (4, 0), (4, 2), (0, 2)], layer=(1, 0))
    c = gf.Component()
    c.add_ref(square, name="named")
    return c


def test_named_references_are_not_labelled_without_a_layer_for_it() -> None:
    with gf.build(tech=gf.Technology(layers=LayerMap("plain", WG=(1, 0)))):
        c = gf.cell(_named_square)()
    assert [inst.explicit_name for inst in c.insts] == ["named"]
    assert c.labels() == []


def test_add_instance_label_warns_without_a_layer_for_it() -> None:
    with gf.build(tech=gf.Technology(layers=LayerMap("plain", WG=(1, 0)))):
        c = _named_square()
        with pytest.warns(UserWarning, match="LABEL_INSTANCE not found"):
            gf.add_pins.add_instance_label(c, c.insts[0], instance_name="named")
    assert c.labels() == [("named", 2.0, 1.0, 1, 0)]


def test_from_yaml_default_labels_match_gdsfactory() -> None:
    c = from_yaml(sample_mmis)
    # gdsfactory 9.51: from_yaml(sample_mmis) labels on LABEL_INSTANCE.
    assert _labels(c) == [("mmi_long", 95.0, 100.0), ("mmi_short", 2.5, 0.0)]


def test_from_yaml_custom_label_function() -> None:
    seen: list[str] = []

    def label(
        component: gf.Component,
        reference: gf.Instance,
        instance_name: str,
        **kwargs: object,
    ) -> None:
        seen.append(instance_name)
        component.add_label(
            text=f"x:{instance_name}", position=reference.center, layer=(1, 0)
        )

    c = from_yaml(sample_mmis, label_instance_function=label)
    assert sorted(seen) == ["mmi_long", "mmi_short"]
    assert _labels(c) == []
    texts = sorted(t for t, *_ in c.labels())
    assert texts == ["x:mmi_long", "x:mmi_short"]


def test_from_yaml_noop_label_function_disables_labels() -> None:
    c = from_yaml(sample_mmis, label_instance_function=lambda **kwargs: None)
    assert _labels(c) == []


def _array_component() -> tuple[gf.Component, object]:
    c = gf.Component()
    a = c.add_ref(
        gf.components.straight(length=10),
        columns=3,
        rows=2,
        column_pitch=20,
        row_pitch=30,
        name="arr",
    )
    return c, a


def test_array_element_port() -> None:
    _, a = _array_component()
    p = a.ports["o2", 2, 1]
    assert p.name == "o2"
    assert _center(p) == (50.0, 30.0)
    assert p.orientation == 0


@pytest.mark.parametrize("key", [("o2", 3, 0), ("o2", 0, 2)])
def test_array_element_port_out_of_range(key: str) -> None:
    _, a = _array_component()
    with pytest.raises(IndexError):
        a.ports[key]


def test_element_port_on_a_single_reference_is_a_key_error() -> None:
    c = gf.Component()
    s = c.add_ref(gf.components.straight(length=5), name="s")
    with pytest.raises(KeyError):
        s.ports["o1", 0, 0]


def test_connect_to_an_element_records_the_element_in_the_netlist() -> None:
    c, a = _array_component()
    b = c.add_ref(gf.components.straight(length=10), name="b")
    b.connect("o1", a.ports["o2", 2, 1])
    assert _center(b.ports["o1"]) == (50.0, 30.0)
    assert _center(b.ports["o2"]) == (60.0, 30.0)
    nets = c.get_netlist()["nets"]
    # gdsfactory 9.51 spells the same net {"p1": "arr<2.1>,o2", "p2": "b,o1"}.
    assert [sorted(n.values()) for n in nets] == [["arr<2.1>,o2", "b,o1"]]


def test_connect_an_element_moves_the_array() -> None:
    c = gf.Component()
    x = c.add_ref(gf.components.straight(length=10), name="x")
    x.dmove((100, 0))
    arr = c.add_ref(
        gf.components.straight(length=10),
        columns=3,
        rows=2,
        column_pitch=20,
        row_pitch=30,
        name="arr",
    )
    arr.connect(arr.ports["o1", 1, 1], x.ports["o2"])
    assert _center(arr.ports["o1", 0, 0]) == (90.0, -30.0)
    assert _center(arr.ports["o1", 1, 1]) == (110.0, 0.0)


def test_make_connection_honours_destination_indices() -> None:
    c = gf.Component()
    sa = c.add_ref(
        gf.components.straight(length=10),
        columns=1,
        rows=3,
        column_pitch=20,
        row_pitch=20,
        name="sa",
    )
    bends = {
        f"b{i}": c.add_ref(gf.components.bend_euler(), name=f"b{i}") for i in range(3)
    }
    instances = {"sa": sa, **bends}
    for i in range(3):
        make_connection(f"b{i}", "o1", "sa", "o2", instances, dst_ia=0, dst_ib=i)
    assert [_center(b.ports["o2"]) for b in bends.values()] == [
        (20.0, 10.0),
        (20.0, 30.0),
        (20.0, 50.0),
    ]
    nets = sorted(sorted(n.values()) for n in c.get_netlist()["nets"])
    assert nets == [[f"b{i},o1", f"sa<0.{i}>,o2"] for i in range(3)]


def test_element_terminal_round_trips_through_from_yaml() -> None:
    """The netlist's `inst<ia.ib>,port` spelling is what from_yaml reads back."""
    yaml = """
name: array_round_trip
instances:
  sa:
    component: straight
    settings: {length: 10}
    array: {columns: 1, rows: 3, column_pitch: 20, row_pitch: 20}
  b1:
    component: bend_euler
connections:
  b1,o1: sa<0.1>,o2
"""
    c = from_yaml(yaml)
    b1 = next(i for i in c.insts if i.name == "b1")
    assert _center(b1.ports["o2"]) == (20.0, 30.0)
    nets = [sorted(n.values()) for n in c.get_netlist()["nets"]]
    assert ["b1,o1", "sa<0.1>,o2"] in nets
