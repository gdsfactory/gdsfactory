"""Relationship filters return entire merged islands, not clipped pieces."""

import gdsfactory as gf
import pytest

PADS = (61, 0)
FRAME = (62, 0)
SELECTED = (63, 0)


@pytest.mark.parametrize(
    ("relation", "invert", "indices"),
    [
        ("interacting", False, [0, 1, 2, 3]),
        ("overlapping", False, [0, 1]),
        ("inside", False, [0]),
        ("interacting", True, [4]),
        ("overlapping", True, [2, 3, 4]),
        ("inside", True, [1, 2, 3, 4]),
    ],
)
def test_select_array_members_in_world_coordinates(
    relation: str, invert: bool, indices: list[int]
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
        result = gf.select(
            source,
            frame,
            relation=relation,
            layer1=PADS,
            layer2=FRAME,
            layer=SELECTED,
            invert=invert,
        )
        assert result.area(SELECTED) == 4 * len(indices)
        assert not gf.boolean(result, expected, "xor").layers


def test_merged_island_is_not_split_at_edge_or_corner() -> None:
    parts = gf.Component()
    for x, y in [(0, 0), (2, 0), (4, 2)]:
        parts.add_rectangle(PADS, x, y, x + 2, y + 2)
    mask = gf.Component()
    mask.add_rectangle(PADS, 0, 0, 3, 2)
    assert gf.select(parts, mask, "overlapping").area(PADS) == 12
    assert not gf.select(parts, mask, "inside").layers
    assert gf.select(parts, mask, "inside", invert=True).area(PADS) == 12


def test_sloping_edge_contact_includes_shared_endpoint() -> None:
    a = gf.Component()
    a.add_polygon([(-1, -6), (-1, 0), (0, 0)], layer=PADS)
    b = gf.Component()
    b.add_rectangle(PADS, 0, 0, 3, 3)
    assert gf.select(a, b, "interacting").area(PADS) == 3
    assert not gf.select(a, b, "overlapping").layers


def test_a_hole_and_its_slit_are_not_material() -> None:
    plate = gf.Component()
    plate.add_rectangle(PADS, 0, 0, 10, 10)
    hole = gf.Component()
    hole.add_rectangle(PADS, 2, 2, 8, 8)
    frame = gf.boolean(plate, hole, "not")
    assert not gf.select(frame, hole, "overlapping").layers
    assert gf.select(frame, hole, "interacting").area(PADS) == 64
    assert not gf.select(plate, frame, "inside").layers
    assert gf.select(frame, plate, "inside").area(PADS) == 64
    assert gf.select(frame, gf.Component(), "interacting", invert=True).area(PADS) == 64


def test_default_overlap_keeps_whole_islands_and_inverts_per_layer() -> None:
    pads, mask = gf.Component(), gf.Component()
    pads.add_rectangle(PADS, 0, 0, 2, 2)
    pads.add_rectangle(PADS, 2, 2, 4, 4)
    pads.add_rectangle(FRAME, 0, 0, 4, 4)
    mask.add_rectangle(PADS, 3, 3, 5, 5)
    assert gf.boolean(pads, mask, "and").area(PADS) == 1
    picked = gf.select(pads, mask)
    assert picked.layers == [PADS]
    assert picked.area(PADS) == 8
    other = gf.select(pads, mask, invert=True)
    assert other.layers == [FRAME]
    assert other.area(FRAME) == 16
    assert gf.select(pads, mask, layer2=PADS).area(FRAME) == 16


@pytest.mark.parametrize("relation", ["interacting", "overlapping", "inside"])
def test_selection_is_not_a_boolean_operation(relation: str) -> None:
    a, b = gf.Component(), gf.Component()
    for operation in (relation, f"not_{relation}"):
        with pytest.raises(ValueError, match="operation"):
            gf.boolean(a, b, operation=operation)
    with pytest.raises(ValueError, match="relation"):
        gf.select(a, b, relation=f"not_{relation}")


def test_select_rejects_overlay_operations_and_invalid_operands() -> None:
    c = gf.Component()
    with pytest.raises(ValueError, match="relation"):
        gf.select(c, c, relation="and")
    with pytest.raises(TypeError, match="gdsfactory.select"):
        gf.select(c, "not a component")
