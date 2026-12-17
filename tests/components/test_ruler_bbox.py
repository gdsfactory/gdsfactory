import gdsfactory as gf
import pytest


@pytest.mark.parametrize("offset", [0.5, 3.0])
def test_ruler_bbox_layers_share_one_box(offset: float) -> None:
    """Every bbox layer is the marks' box grown by bbox_offset, as in gdsfactory9.

    Computing the box after each added layer grew every later layer by another
    offset, which also moves a ruler placed by its bounding box.
    """
    marks = gf.c.ruler()
    x0, y0, x1, y1 = marks.xmin, marks.ymin, marks.xmax, marks.ymax
    layers = ("WG", "M1", "M2")
    ruler = gf.c.ruler(bbox_layers=layers, bbox_offset=offset)
    expected = [x0 - offset, y0 - offset, x1 + offset, y1 + offset]
    for layer in layers:
        (a, b), (c, d) = ruler.dbbox_bounds(layer)
        assert [a, b, c, d] == pytest.approx(expected, abs=1e-3), layer
    got = [ruler.xmin, ruler.ymin, ruler.xmax, ruler.ymax]
    assert got == pytest.approx(expected, abs=1e-3)
