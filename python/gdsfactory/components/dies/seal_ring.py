import gdsfactory as gf
from gdsfactory.component_functions.couplers._helpers import snap2
from gdsfactory.component_functions.vias.via_stack import (
    via_stack,
    via_stack_corner45_extended,
)
import gdsfactory.component_functions as cf


@gf.cell
def seal_ring(
    size=(500.0, 500.0),
    seal="via_stack",
    width=10.0,
    padding=10.0,
    with_north=True,
    with_south=True,
    with_east=True,
    with_west=True,
):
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
    return cf.seal_ring(
        size=size,
        seal=seal,
        width=width,
        padding=padding,
        with_north=with_north,
        with_south=with_south,
        with_east=with_east,
        with_west=with_west,
    )


@gf.cell
def seal_ring_segmented(
    size=(500.0, 500.0),
    length_segment=10.0,
    width_segment=3.0,
    spacing_segment=2.0,
    corner="via_stack_corner45_extended",
    via_stack="via_stack_m1_mtop",
    with_north=True,
    with_south=True,
    with_east=True,
    with_west=True,
):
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
    return cf.seal_ring_segmented(
        size=size,
        length_segment=length_segment,
        width_segment=width_segment,
        spacing_segment=spacing_segment,
        corner=corner,
        via_stack=via_stack,
        with_north=with_north,
        with_south=with_south,
        with_east=with_east,
        with_west=with_west,
    )
