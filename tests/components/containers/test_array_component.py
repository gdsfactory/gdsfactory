import gdsfactory as gf
import pytest


def test_array_errors() -> None:
    with pytest.raises(ValueError, match="rows = 2 > 1 require nonzero row_pitch"):
        gf.components.array(rows=2, row_pitch=0)

    with pytest.raises(
        ValueError, match="columns = 2 > 1 require nonzero column_pitch"
    ):
        gf.components.array(columns=2, column_pitch=0)


def test_array_size() -> None:
    column_pitch = 150.0
    row_pitch = 150.0
    size = (450.0, 300.0)

    c1 = gf.components.array(size=size, column_pitch=column_pitch, row_pitch=row_pitch)

    c2 = gf.components.array(
        columns=int(size[0] / column_pitch),
        rows=int(size[1] / row_pitch),
        column_pitch=column_pitch,
        row_pitch=row_pitch,
    )

    assert len(c1.insts) == len(c2.insts)


def test_array_auto_rename_ports() -> None:
    c1 = gf.components.array()
    c2 = gf.components.array(auto_rename_ports=True)
    assert len(c1.ports) == len(c2.ports)
    assert {p.name for p in c1.ports} != {p.name for p in c2.ports}


def test_array_ports() -> None:
    for rows in range(1, 6):
        for columns in range(1, 6):
            c = gf.components.array("compass", rows=rows, columns=columns)
            assert len(c.ports) == 4 * rows * columns


def test_array_pitch_can_be_negative() -> None:
    c = gf.components.array(
        "straight", columns=3, rows=2, column_pitch=-40, row_pitch=-30
    )
    assert c["o1_2_3"].center == (-80, -30)
    assert c.xmin == -80


def test_array_smaller_than_its_pitch_has_one_row() -> None:
    c = gf.components.array(
        "straight", size=(300, 100), column_pitch=100, row_pitch=150
    )
    assert len(c.ports) == 6


def test_centered_hexagonal_array_ports_are_on_the_elements() -> None:
    c = gf.components.array_hexagonal(
        "straight", columns=2, rows=2, pitch=40, centered=True
    )
    assert (c.xmin, c.xmax) == (-35, 35)
    assert c["o1_1_1"].center == pytest.approx((-35, -17.321), abs=1e-3)
    assert c["o2_1_2"].center == pytest.approx((15, -17.321), abs=1e-3)


def test_array_size_uses_the_magnitude_of_the_pitch() -> None:
    c = gf.components.array("straight", size=(120, 60), column_pitch=-40, row_pitch=-30)
    assert c["o1_2_3"].center == (-80, -30)
    with pytest.raises(ValueError, match="nonzero"):
        gf.components.array("straight", size=(120, 60), column_pitch=0)
