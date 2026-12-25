"""Named points describe the current axis-aligned bounds, not the local axes."""

import gdsfactory as gf
import pytest


@pytest.mark.parametrize(
    ("short", "long", "expected"),
    [
        ("nw", "north_west", (0, 4)),
        ("cn", "center_north", (5, 4)),
        ("ne", "north_east", (10, 4)),
        ("cw", "center_west", (0, 2)),
        ("c", "center", (5, 2)),
        ("ce", "center_east", (10, 2)),
        ("sw", "south_west", (0, 0)),
        ("cs", "center_south", (5, 0)),
        ("se", "south_east", (10, 0)),
    ],
)
def test_component_and_instance_points(
    short: str, long: str, expected: tuple[int, int]
) -> None:
    child = gf.c.rectangle(size=(10, 4))
    parent = gf.Component()
    ref = parent << child
    for name in (short, long):
        assert getattr(child, name) == expected
        assert getattr(ref, name) == expected
        with pytest.raises(AttributeError):
            setattr(child, name, (1, 2))

    setattr(ref, short, (23, -7))
    assert getattr(ref, long) == (23, -7)
    assert ref.origin == (23 - expected[0], -7 - expected[1])
    setattr(ref, long, expected)
    assert ref.origin == (0, 0)
    assert getattr(child, short) == expected


def test_rotated_move_and_relative_assignment() -> None:
    parent = gf.Component()
    child = gf.c.rectangle(size=(10, 4))
    a = parent.add_ref(child, x=20, y=30)
    b = parent << child
    b.rotate(90)
    b.move(b.cw, (200, 80))
    assert (b.xmin, b.y) == (200, 80)
    assert b.center == (202, 80)

    target = a.north_east.offset(10, 5)
    b.center_west = target
    assert target == (40, 39)
    assert b.cw == (40, 39)
    assert b.angle == 90
    assert a.ne == (30, 34)
    a.movex(100)
    assert a.ne == (130, 34)
    assert target == b.cw == (40, 39)


def test_rotation_pivot_and_array_bounds() -> None:
    parent = gf.Component()
    ref = parent.add_ref(gf.c.rectangle(size=(10, 4)), columns=2, column_pitch=20)
    assert ref.cn == (15, 4)
    ref.rotate(90, center=ref.ne)
    assert ref.sw == (30, -26)
    assert ref.ne == (34, 4)
