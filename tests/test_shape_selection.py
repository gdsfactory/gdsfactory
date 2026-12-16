"""Relationship filters return entire merged islands, not clipped pieces."""

import gdsfactory as gf
import pytest

PADS = (61, 0)
FRAME = (62, 0)
SELECTED = (63, 0)


@pytest.mark.parametrize(
    ("operation", "indices"),
    [
        ("interacting", [0, 1, 2, 3]),
        ("overlapping", [0, 1]),
        ("inside", [0]),
        ("not_interacting", [4]),
        ("not_overlapping", [2, 3, 4]),
        ("not_inside", [1, 2, 3, 4]),
    ],
)
def test_select_array_members_in_world_coordinates(
    operation: str, indices: list[int]
) -> None:
    pad = gf.Component()
    pad.add_rectangle(PADS, 0, 0, 2, 2)
    design = gf.Component()
    pads = design.add_ref(pad, columns=5, rows=1, column_pitch=4)
    pads.move((10, 3))
    frame = gf.Component()
    frame.add_rectangle(FRAME, 10, 3, 11, 5)  # two abutting halves cover pad 0
    frame.add_rectangle(FRAME, 11, 3, 12, 5)
    frame.add_rectangle(FRAME, 15, 4, 16, 6)  # partial overlap
    frame.add_rectangle(FRAME, 18, 5, 19, 7)  # edge contact
    frame.add_rectangle(FRAME, 24, 5, 25, 7)  # point contact
    expected = gf.Component()
    for i in indices:
        expected.add_rectangle(SELECTED, 10 + 4 * i, 3, 12 + 4 * i, 5)
    for source in (pads, design):
        result = gf.boolean(
            source, frame, operation, layer1=PADS, layer2=FRAME, layer=SELECTED
        )
        assert result.area(SELECTED) == 4 * len(indices)
        assert not gf.boolean(result, expected, "xor").layers


def test_merged_island_is_not_split_at_edge_or_corner() -> None:
    parts = gf.Component()
    for x, y in [(0, 0), (2, 0), (4, 2)]:
        parts.add_rectangle(PADS, x, y, x + 2, y + 2)
    mask = gf.Component()
    mask.add_rectangle(PADS, 0, 0, 3, 2)
    assert gf.boolean(parts, mask, "overlapping").area(PADS) == 12
    assert not gf.boolean(parts, mask, "inside").layers
    assert gf.boolean(parts, mask, "not_inside").area(PADS) == 12


def test_sloping_edge_contact_includes_shared_endpoint() -> None:
    a = gf.Component()
    a.add_polygon([(-1, -6), (-1, 0), (0, 0)], layer=PADS)
    b = gf.Component()
    b.add_rectangle(PADS, 0, 0, 3, 3)
    assert gf.boolean(a, b, "interacting").area(PADS) == 3
    assert not gf.boolean(a, b, "overlapping").layers


def test_a_hole_and_its_slit_are_not_material() -> None:
    plate = gf.Component()
    plate.add_rectangle(PADS, 0, 0, 10, 10)
    hole = gf.Component()
    hole.add_rectangle(PADS, 2, 2, 8, 8)
    frame = gf.boolean(plate, hole, "not")
    assert not gf.boolean(frame, hole, "overlapping").layers
    assert gf.boolean(frame, hole, "interacting").area(PADS) == 64
    assert not gf.boolean(plate, frame, "inside").layers
    assert gf.boolean(frame, plate, "inside").area(PADS) == 64
    assert gf.boolean(frame, gf.Component(), "not_interacting").area(PADS) == 64
