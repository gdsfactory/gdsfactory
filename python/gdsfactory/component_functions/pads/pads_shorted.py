"""pads.pads_shorted: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import gdsfactory as gf
import gdsfactory.typings as gt

__all__ = ["pads_shorted"]


def pads_shorted(
    pad: gt.ComponentSpecOrComponent = "pad",
    columns: int = 8,
    pad_pitch: float = 150.0,
    layer_metal: gt.LayerSpec = "MTOP",
    metal_width: float = 10.0,
    *,
    rectangle: gt.ComponentSpecOrComponent,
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
    c = gf.Component("pads_shorted")
    one = gf.get_component(pad)
    for i in range(columns):
        (c << one).movex(i * pad_pitch - columns / 2 * pad_pitch + pad_pitch / 2)
    c << gf.get_cell(rectangle)(
        size=(pad_pitch * (columns - 1), metal_width), layer=layer_metal, centered=True
    )
    return c
