"""dies.seal_ring: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import gdsfactory as gf
import gdsfactory.typings as gt
from gdsfactory.component_functions.couplers._helpers import snap2

__all__ = ["seal_ring", "seal_ring_segmented"]


def seal_ring(
    size: tuple[float, float] = (500.0, 500.0),
    seal: gt.ComponentSpecOrComponent = "via_stack",
    width: float = 10.0,
    padding: float = 10.0,
    with_north: bool = True,
    with_south: bool = True,
    with_east: bool = True,
    with_west: bool = True,
) -> gf.Component:
    """Returns a continuous seal ring boundary at the chip/die.

    Prevents cracks from spreading and shields when connected to ground.

    Args:
        size: of the seal.
        seal: function for the seal.
        width: of the seal.
        padding: from component to seal.
        with_north: includes seal.
        with_south: includes seal.
        with_east: includes seal.
        with_west: includes seal.

    Notes:
        A seal ring round a `size` die at the origin: a `seal` bar `width` wide
        on each side, `padding` out from it.
    """
    c = gf.Component("seal_ring")
    sx, sy = snap2(size[0]), snap2(size[1])
    size_x, size_y = size
    x = size_x / 2
    ymin_north = snap2(size_y + padding)
    ymax_south = snap2(size_y - sy - padding)
    north_south = gf.get_component(seal, size=(sx + 2 * padding + 2 * width, width))
    east_west = gf.get_component(seal, size=(width, sy + 2 * padding))
    if with_north:
        north = c << north_south
        north.ymin = ymin_north
        north.x = x
    if with_east:
        east = c << east_west
        east.xmin = size_x + padding
        east.ymax = ymin_north
    if with_west:
        west = c << east_west
        west.xmax = -padding
        west.ymax = ymin_north
    if with_south:
        south = c << north_south
        south.ymax = ymax_south
        south.x = x
    return c


def _segment(
    via_stack: gt.ComponentSpecOrComponent, size_x: float, size_y: float
) -> gf.Component:
    """A via-stack segment sized by `size`."""
    return gf.get_component(via_stack, size=(size_x, size_y))


def seal_ring_segmented(
    size: tuple[float, float] = (500.0, 500.0),
    length_segment: float = 10.0,
    width_segment: float = 3.0,
    spacing_segment: float = 2.0,
    corner: gt.ComponentSpecOrComponent = "via_stack_corner45_extended",
    via_stack: gt.ComponentSpecOrComponent = "via_stack_m1_mtop",
    with_north: bool = True,
    with_south: bool = True,
    with_east: bool = True,
    with_west: bool = True,
) -> gf.Component:
    """Segmented Seal ring.

    Args:
        size: of the seal ring.
        length_segment: length of each segment.
        width_segment: width of each segment.
        spacing_segment: spacing between segments.
        corner: corner component.
        via_stack: via_stack component.
        with_north: includes seal.
        with_south: includes seal.
        with_east: includes seal.
        with_west: includes seal.

    Notes:
        A segmented seal ring: four `corner`s joined by rows of `via_stack`
        segments, an inner row on each included side.
    """
    c = gf.Component("seal_ring_segmented")
    corner = gf.get_component(corner, width=width_segment)
    xmax, ymax = size
    tl = c << corner
    tl.xmin = 0.0
    tl.ymax = ymax
    tr = (c << corner).mirror()
    tr.xmax = xmax
    tr.ymax = ymax
    bl = (c << corner).mirror_y()
    br = (c << corner).mirror().mirror_y()
    bl.xmin = 0.0
    bl.ymin = 0.0
    br.xmax = xmax
    br.ymin = 0.0
    horizontal = _segment(via_stack, length_segment, width_segment)
    vertical = _segment(via_stack, width_segment, length_segment)
    # A custom segment can be larger than requested (a via stack with layer
    # offsets or correct_size), so space and count rows by its actual size.
    row_height, row_width = horizontal.ysize, vertical.xsize
    pitch_h = horizontal.xsize + spacing_segment
    pitch_v = vertical.ysize + spacing_segment

    def row_count(span: float, pitch: float) -> int:
        # The stagger changes the available span. N segments need N-1 gaps:
        # the last one may abut the corner, but never extend into it.
        return int((span + spacing_segment) / pitch + 1e-9)

    def row_h(x0: float, x1: float, y: float) -> None:
        count = row_count(x1 - x0, pitch_h)
        for n in range(count):
            ref = c << horizontal
            ref.xmin = x0 + n * pitch_h
            ref.ymax = y

    def row_v(y0: float, y1: float, x: float) -> None:
        count = row_count(y1 - y0, pitch_v)
        for n in range(count):
            ref = c << vertical
            ref.ymin = y0 + n * pitch_v
            ref.xmax = x

    if with_north:
        start = tl.xmax + spacing_segment
        row_h(start, tr.xmin, tl.ymax)
        row_h(start + pitch_h / 2, tr.xmin, tl.ymax - row_height - spacing_segment)
    if with_south:
        start = bl.xmax + spacing_segment
        row_h(start, br.xmin, bl.ymin + row_height)
        row_h(
            start + spacing_segment, br.xmin, bl.ymin + 2 * row_height + spacing_segment
        )
    if with_east:
        start = br.ymax
        row_v(start, tr.ymin, br.xmax)
        row_v(start + pitch_v / 2, tr.ymin, br.xmax - row_width - spacing_segment)
    if with_west:
        start = bl.ymax
        row_v(start, tl.ymin, bl.xmin + row_width)
        row_v(start + pitch_v / 2, tl.ymin, bl.xmin + 2 * row_width + spacing_segment)
    return c
