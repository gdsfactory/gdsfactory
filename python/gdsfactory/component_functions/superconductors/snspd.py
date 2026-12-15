"""superconductors.snspd: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import numpy as np

import gdsfactory as gf
import gdsfactory.typings as gt

__all__ = ["snspd"]


def snspd(
    wire_width: float = 0.2,
    wire_pitch: float = 0.6,
    size: tuple[float, float] = (10.0, 8.0),
    num_squares: int | None = 0,
    turn_ratio: float = 4.0,
    terminals_same_side: bool = False,
    layer: gt.LayerSpec = "WG",
    port_type: str = "electrical",
    *,
    compass: gt.ComponentSpecOrComponent,
    optimal_hairpin: gt.ComponentSpecOrComponent,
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
    xsize, ysize = size
    num_meanders = int(np.ceil(ysize / wire_pitch))
    c = gf.Component("snspd")
    hairpin = gf.get_cell(optimal_hairpin)(
        width=wire_width,
        pitch=wire_pitch,
        turn_ratio=turn_ratio,
        length=xsize / 2,
        num_pts=20,
        layer=layer,
    )
    if (not terminals_same_side and num_meanders % 2 == 0) or (
        terminals_same_side and num_meanders % 2 == 1
    ):
        num_meanders += 1
    lead = gf.get_cell(compass)(size=(xsize / 2, wire_width), layer=layer)
    start = c << lead
    previous = (c << hairpin).connect("e1", start["e3"])
    alternate = True
    last = None
    for _ in range(2, num_meanders):
        hp = c << hairpin
        if alternate:
            hp.connect("e2", previous["e2"])
        else:
            hp.connect("e1", previous["e1"])
        last = hp["e2"] if terminals_same_side else hp["e1"]
        previous = hp
        alternate = not alternate
    finish = c << lead
    if last is not None:
        finish.connect("e3", last)
    c.add_port("e1", port=start["e1"], port_type=port_type)
    c.add_port("e2", port=finish["e1"], port_type=port_type)
    c.add_pin("e1", ["e1"])
    c.add_pin("e2", ["e2"])
    # gdsfactory flattens here, so the netlist records no instances.
    c.flatten()
    return c
