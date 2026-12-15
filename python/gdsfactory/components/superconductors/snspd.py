import gdsfactory as gf
import numpy as np
from gdsfactory.component_functions.shapes.compass import compass
from gdsfactory.component_functions.superconductors.optimal_hairpin import (
    optimal_hairpin,
)
import gdsfactory.component_functions as cf


@gf.cell(symbol="nanowire-detector")
def snspd(
    wire_width=0.2,
    wire_pitch=0.6,
    size=(10.0, 8.0),
    num_squares=0,
    turn_ratio=4.0,
    terminals_same_side=False,
    layer="WG",
    port_type="electrical",
):
    """Creates an optimally-rounded SNSPD.

    Args:
        wire_width: Width of the wire.
        wire_pitch: Distance between two adjacent wires. Must be greater than `width`.
        size: Float2 (width, height) of the rectangle formed by the outer boundary of the SNSPD.
        num_squares: int | None = None Total number of squares inside the SNSPD length.
        turn_ratio: float Specifies how much of the SNSPD width is dedicated to the 180 degree turn. A `turn_ratio` of 10 will result in 20% of the width being comprised of the turn.
        terminals_same_side: If True, both ports will be located on the same side of the SNSPD.
        layer: layer spec to put polygon geometry on.
        port_type: type of port to add to the component.

    Notes:
        A superconducting nanowire single-photon detector: a meander of
        `optimal_hairpin`s filling `size`, between two leads `e1` and `e2`.
        `num_squares` is gdsfactory9's, which only matters when a size is missing;
        here both sizes are given, so it is ignored.
    """
    return cf.snspd(
        wire_width=wire_width,
        wire_pitch=wire_pitch,
        size=size,
        num_squares=num_squares,
        turn_ratio=turn_ratio,
        terminals_same_side=terminals_same_side,
        layer=layer,
        port_type=port_type,
        compass="compass",
        optimal_hairpin="optimal_hairpin",
    )
