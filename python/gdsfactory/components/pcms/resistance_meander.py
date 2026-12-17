import gdsfactory as gf
import gdsfactory.component_functions as cf
import gdsfactory.typings as gt

__all__ = ["resistance_meander", "resistance_meander_net", "resistance_meander_row"]


@gf.cell
def resistance_meander_row(
    length_row: float = 24.0, width: float = 1.0, res_layer: str = "MTOP"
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
    return cf.resistance_meander_row(
        length_row=length_row,
        width=width,
        res_layer=res_layer,
        rectangle=gf.c.rectangle,
    )


@gf.cell
def resistance_meander_net(
    num_rows: int = 23,
    length_row: float = 24.0,
    width: float = 1.0,
    res_layer: str = "MTOP",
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
    return cf.resistance_meander_net(
        num_rows=num_rows,
        length_row=length_row,
        width=width,
        res_layer=res_layer,
        rectangle=gf.c.rectangle,
        resistance_meander_row="resistance_meander_row",
    )


@gf.cell
def resistance_meander(
    pad_size: tuple[float, float] = (50.0, 50.0),
    num_squares: int = 1000,
    width: float = 1.0,
    res_layer: gt.LayerSpec = "MTOP",
    pad_layer: gt.LayerSpec = "MTOP",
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
    return cf.resistance_meander(
        pad_size=pad_size,
        num_squares=num_squares,
        width=width,
        res_layer=res_layer,
        pad_layer=pad_layer,
        rectangle=gf.c.rectangle,
        resistance_meander_net="resistance_meander_net",
    )
