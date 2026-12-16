import gdsfactory as gf
import gdsfactory.component_functions as cf
import gdsfactory.typings as gt

__all__ = ["pads_shorted"]


@gf.cell
def pads_shorted(
    pad: gt.ComponentSpecOrComponent = "pad",
    columns: int = 8,
    pad_pitch: float = 150.0,
    layer_metal: gt.LayerSpec = "MTOP",
    metal_width: float = 10.0,
) -> gf.Component:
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
        rectangle=gf.c.rectangle,
    )
