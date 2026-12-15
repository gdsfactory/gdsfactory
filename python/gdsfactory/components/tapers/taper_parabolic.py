import gdsfactory as gf
import gdsfactory.component_functions as cf
import gdsfactory.typings as gt

__all__ = ["taper_parabolic"]


@gf.cell(symbol="taper")
def taper_parabolic(
    length: float = 20.0,
    width1: float = 0.5,
    width2: float = 5.0,
    exp: float = 0.5,
    npoints: int = 100,
    layer: gt.LayerSpec = "WG",
) -> gf.Component:
    """Returns a parabolic_taper.

    Args:
        length: in um.
        width1: in um.
        width2: in um.
        exp: exponent.
        npoints: number of points.
        layer: layer spec.

    Notes:
        A taper whose width grows as `width1 + (width2 - width1) * t**exp`.
    """
    return cf.taper_parabolic(
        length=length,
        width1=width1,
        width2=width2,
        exp=exp,
        npoints=npoints,
        layer=layer,
    )
