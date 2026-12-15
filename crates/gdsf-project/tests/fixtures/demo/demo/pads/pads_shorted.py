import gdsfactory as gf
from gdsfactory.component_functions.pads.pad import pad
from gdsfactory.component_functions.shapes.rectangle import rectangle
import gdsfactory.component_functions as cf


@gf.cell
def pads_shorted(
    pad="pad", columns=8, pad_pitch=150.0, layer_metal="MTOP", metal_width=10.0
):
    """Returns a 1D array of shorted_pads.

    Args:
        pad: pad spec.
        columns: number of columns.
        pad_pitch: in um
        layer_metal: for the short.
        metal_width: for the short.

    Notes:
        A row of `columns` `pad`s centred on the origin, shorted by a
        `metal_width` bar along their centres.
    """
    return cf.pads_shorted(
        pad=pad,
        columns=columns,
        pad_pitch=pad_pitch,
        layer_metal=layer_metal,
        metal_width=metal_width,
        rectangle="rectangle",
    )
