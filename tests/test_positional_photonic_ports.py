"""Numbering clockwise must not reorder a positional port interface."""

import gdsfactory as gf
import pytest


@pytest.mark.parametrize(
    ("name", "order"),
    [
        ("coupler_straight", "o1 o2 o4 o3"),
        ("coupler90", "o1 o4 o2 o3"),
        ("coupler90circular", "o1 o4 o2 o3"),
        ("crossing", "o3 o2 o1 o4"),
        ("crossing_etched", "o3 o2 o1 o4"),
        ("crossing_linear_taper", "o3 o2 o1 o4"),
        ("ring_single", "o2 o1"),
        ("mzi2x2_2x2", "o1 o2 o4 o3"),
        ("mzi_lattice", "o1 o2 o4 o3"),
        ("mzi_phase_shifter", "o1 o2 e1 e3 e6 e8 e2 e4 e5 e7"),
    ],
)
def test_ports_iterate_in_construction_order(name: str, order: str) -> None:
    for _ in range(2):
        cell = gf.get_component(name)
        assert [port.name for port in cell.ports] == order.split()


def test_nxn_iterates_along_each_constructed_side() -> None:
    c = gf.c.nxn(west=2, east=3, north=2, south=3)
    assert list(c.ports.names()) == "o1 o2 o7 o6 o5 o3 o4 o10 o9 o8".split()
    assert [p.orientation for p in c.ports] == [180] * 2 + [0] * 3 + [90] * 2 + [
        270
    ] * 3
    assert c["o7"].y < c["o6"].y < c["o5"].y
    assert c["o10"].x < c["o9"].x < c["o8"].x


def test_mmi_position_arguments_define_iteration_not_numbering() -> None:
    c = gf.c.mmi(
        inputs=2,
        outputs=3,
        input_positions=[1, -1],
        output_positions=[1.25, -1.25, 0],
    )
    assert [p.y for p in c.ports] == [1, -1, 1.25, -1.25, 0]
    assert list(c.ports.names()) == ["o2", "o1", "o3", "o5", "o4"]
    assert list(gf.c.mmi().ports.names()) == ["o1", "o5", "o4", "o3", "o2"]
