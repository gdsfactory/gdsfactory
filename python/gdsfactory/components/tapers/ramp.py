import gdsfactory as gf
import gdsfactory.component_functions as cf
import gdsfactory.typings as gt

__all__ = ["ramp"]


@gf.cell(symbol="taper")
def ramp(
    length: float = 10.0,
    width1: float = 5.0,
    width2: float | None = 8.0,
    layer: gt.LayerSpec = "WG",
) -> gf.Component:
    """Return a ramp component.

    Based on phidl.

    Args:
        length: Length of the ramp section.
        width1: Width of the start of the ramp section.
        width2: Width of the end of the ramp section (defaults to width1).
        layer: Specific layer to put polygon geometry on.

    Notes:
        A one-sided taper: flat along y=0, from `width1` to `width2`.
    """
    return cf.ramp(length=length, width1=width1, width2=width2, layer=layer)
