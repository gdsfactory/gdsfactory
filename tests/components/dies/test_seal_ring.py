"""Rows of the segmented seal ring keep their spacing."""

from itertools import combinations

import gdsfactory as gf
import pytest


@gf.cell
def _padded_segment(size: tuple[float, float] = (10.0, 3.0)) -> gf.Component:
    return gf.c.rectangle(size=(size[0] + 3, size[1] + 3), layer="M1")


def _gap(
    a: tuple[float, float, float, float], b: tuple[float, float, float, float]
) -> float:
    return max(b[0] - a[2], a[0] - b[2], b[1] - a[3], a[1] - b[3])


def _bands(intervals: list[tuple[float, float]]) -> list[tuple[float, float]]:
    return sorted({(round(start, 6), round(end, 6)) for start, end in intervals})


@pytest.mark.parametrize(("size", "outer_count"), [(202.0, 10), (205.0, 11)])
def test_staggered_rows_clear_both_corners(size: float, outer_count: int) -> None:
    # At 205 µm the horizontal outer rows fit 11 built segments of 13 µm
    # and 11 gaps of 2 µm exactly. The staggered inner rows only fit 10.
    c = gf.c.seal_ring_segmented(
        size=(size, size),
        corner=gf.c.rectangle(size=(20, 20), layer="M1"),
        via_stack=_padded_segment,
        spacing_segment=2,
    )
    boxes = [(i.xmin, i.ymin, i.xmax, i.ymax) for i in c.insts]
    # Unlike two adjacent segments, a segment may abut the corner cell.
    corners, segments = boxes[:4], boxes[4:]
    for corner in corners:
        for segment in segments:
            assert _gap(corner, segment) >= -1e-9, (corner, segment)
    for a, b in combinations(segments, 2):
        assert _gap(a, b) >= 2 - 1e-9
    assert len(segments) == 4 * (outer_count + 10)


def test_rows_use_the_built_segment_size_and_stay_inside() -> None:
    size, spacing = 200.0, 2.0
    c = gf.c.seal_ring_segmented(
        size=(size, size), via_stack=_padded_segment, spacing_segment=spacing
    )
    boxes = [
        (i.xmin, i.ymin, i.xmax, i.ymax)
        for i in c.insts
        if "padded_segment" in i.cell.name
    ]
    assert boxes
    for a, b in combinations(boxes, 2):
        assert _gap(a, b) >= spacing - 1e-9
    for xmin, ymin, xmax, ymax in boxes:
        assert 0 <= xmin and xmax <= size and 0 <= ymin and ymax <= size

    horizontal = [b for b in boxes if b[2] - b[0] > b[3] - b[1]]
    vertical = [b for b in boxes if b[3] - b[1] > b[2] - b[0]]
    assert len(horizontal) + len(vertical) == len(boxes)

    y_bands = _bands([(b[1], b[3]) for b in horizontal])
    x_bands = _bands([(b[0], b[2]) for b in vertical])
    for bands, axis in ((y_bands, (1, 3)), (x_bands, (0, 2))):
        assert len(bands) == 4
        assert bands[0][0] == 0 and bands[-1][1] == size
        assert bands[1][0] - bands[0][1] == pytest.approx(spacing)
        assert bands[3][0] - bands[2][1] == pytest.approx(spacing)

    for groups, along, across in (
        (horizontal, (0, 2), (1, 3)),
        (vertical, (1, 3), (0, 2)),
    ):
        by_band: dict[tuple[float, float], list[tuple[float, ...]]] = {}
        for box in groups:
            by_band.setdefault((box[across[0]], box[across[1]]), []).append(box)
        for row in by_band.values():
            row.sort(key=lambda box: box[along[0]])
            for a, b in zip(row, row[1:]):
                assert b[along[0]] - a[along[1]] == pytest.approx(spacing)
