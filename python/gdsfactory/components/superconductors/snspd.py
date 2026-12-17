import gdsfactory as gf
import gdsfactory.component_functions as cf
import gdsfactory.typings as gt

__all__ = ["snspd"]


@gf.cell(symbol="nanowire-detector")
def snspd(
    wire_width: float = 0.2,
    wire_pitch: float = 0.6,
    size: tuple[float, float] = (10.0, 8.0),
    num_squares: int | None = 0,
    turn_ratio: float = 4.0,
    terminals_same_side: bool = False,
    layer: gt.LayerSpec = "WG",
    port_type: str = "electrical",
) -> gf.Component:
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
        compass=gf.c.compass,
        optimal_hairpin="optimal_hairpin",
    )
