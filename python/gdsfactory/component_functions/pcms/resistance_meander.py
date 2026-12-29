"""pcms.resistance_meander: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import numpy as np

import gdsfactory as gf
import gdsfactory.typings as gt
from gdsfactory.snap import snap_to_grid2x

__all__ = ["resistance_meander", "resistance_meander_net", "resistance_meander_row"]


def resistance_meander_row(
    length_row: float = 24.0,
    width: float = 1.0,
    res_layer: str = "MTOP",
    *,
    rectangle: gt.ComponentSpecOrComponent,
) -> gf.Component:
    """Returns a meander row with the corner square that joins it to the next row.

    Args:
        length_row: length of the row (microns).
        width: width of the squares (microns).
        res_layer: resistance layer.

    Notes:
        One row of a meander: a `length_row` bar and the corner below its east
        end.
    """
    c = gf.Component("resistance_meander_row")
    c << gf.get_cell(rectangle)(size=(length_row, width), layer=res_layer)
    (c << gf.get_cell(rectangle)(size=(width, width), layer=res_layer)).move(
        (length_row - width, -width)
    )
    return c


def resistance_meander_net(
    num_rows: int = 23,
    length_row: float = 24.0,
    width: float = 1.0,
    res_layer: str = "MTOP",
    *,
    rectangle: gt.ComponentSpecOrComponent,
    resistance_meander_row: gt.ComponentSpecOrComponent,
) -> gf.Component:
    """Returns the meander wire, without the pads.

    Args:
        num_rows: number of rows in the meander.
        length_row: length of each row (microns).
        width: width of the squares (microns).
        res_layer: resistance layer.

    Notes:
        The meander of `resistance_meander`: `num_rows` rows, every other one
        mirrored, with a square at each end.
    """
    c = gf.Component("resistance_meander_net")
    row_and_corner = gf.get_cell(resistance_meander_row)(
        length_row=length_row, width=width, res_layer=res_layer
    )
    row = gf.get_cell(rectangle)(size=(length_row, width), layer=res_layer)
    col = gf.get_cell(rectangle)(size=(width, width), layer=res_layer)
    n = 1
    for i in range(num_rows):
        d = c << (row_and_corner if i != num_rows - 1 else row)
        if n % 2 == 0:
            d.mirror_x(d.x)
        d.movey(-(n - 1) * row_and_corner.ysize)
        n += 1
    (c << col).movex(-width)
    (c << col).movey(-(n - 2) * row_and_corner.ysize).movex(length_row)
    return c


def resistance_meander(
    pad_size: tuple[float, float] = (50.0, 50.0),
    num_squares: int = 1000,
    width: float = 1.0,
    res_layer: gt.LayerSpec = "MTOP",
    pad_layer: gt.LayerSpec = "MTOP",
    *,
    rectangle: gt.ComponentSpecOrComponent,
    resistance_meander_net: gt.ComponentSpecOrComponent,
) -> gf.Component:
    """Return meander to test resistance.

    based on phidl.geometry

    Args:
        pad_size: Size of the two matched impedance pads (microns).
        num_squares: Number of squares comprising the resonator wire.
        width: The width of the squares (microns).
        res_layer: resistance layer.
        pad_layer: pad layer.

    Notes:
        A meandering resistor of `num_squares` squares between two pads.
    """
    x, z = pad_size
    if x <= 0 or z <= 0:
        raise ValueError("Pad must have positive, real dimensions")
    if width > z:
        raise ValueError("Width of cell cannot be greater than height of pad")
    if num_squares < 3:
        raise ValueError(
            f"num_squares={num_squares} must be at least 3: a row and its two ends"
        )
    if width <= 0:
        raise ValueError("Width of cell must be a positive real number")
    num_rows = int(np.floor(z / (2 * width)))
    # A row is at least one square long. With the corners between the rows and
    # the two ends, that takes 2 * num_rows + 1 squares.
    num_rows = min(num_rows, int((num_squares - 1) // 2))
    if num_rows % 2 == 0:
        num_rows -= 1
    num_rows = max(num_rows, 1)
    num_columns = num_rows - 1
    squares_in_row = (num_squares - num_columns - 2) / num_rows
    # `rectangle` draws even lengths: an odd one leaves 1 nm between the last
    # row and its end square.
    length_row = snap_to_grid2x(squares_in_row * width)
    c = gf.Component("resistance_meander")
    pad = gf.get_cell(rectangle)(size=(x, z), layer=pad_layer)
    pad1 = (c << pad).movex(-x - width)
    (c << pad).movex(length_row + width)
    net = c << gf.get_cell(resistance_meander_net)(
        num_rows=num_rows, length_row=length_row, width=width, res_layer=res_layer
    )
    net.ymin = pad1.ymin
    # gdsfactory flattens here, so the netlist records no instances.
    c.flatten()
    return c
