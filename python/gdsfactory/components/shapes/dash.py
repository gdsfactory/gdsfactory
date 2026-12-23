import gdsfactory as gf
import gdsfactory.component_functions as cf
import gdsfactory.typings as gt

__all__ = ["dash"]


@gf.cell
def dash(
    width: float = 10.0,
    width_end: float = 1.0,
    length: float = 20.0,
    taper_length: float = 5.0,
    tip_length: float = 2.0,
    n_bezier_points: int = 30,
    layer: gt.LayerSpec = "WG",
) -> gf.Component:
    """Returns a dash shape with Bezier-curved tapered tips.

    An elongated shape wider in the middle (width) that tapers via
    Bezier curves to a narrower tip (width_end) at each end. Based on
    the pyNISTtoolbox Dash pattern.

    Args:
        width: width at the center/body of the dash.
        width_end: width at the tips.
        length: total length of the straight body section.
        taper_length: length of each tapered transition.
        tip_length: length of each rounded tip beyond the taper, capped where a
            longer control handle would make the tip Bezier cross itself.
        n_bezier_points: points per Bezier curve segment.
        layer: layer spec.

    Notes:
        A dash: a `width` bar `length` long whose ends taper, on Bezier curves,
        to rounded tips `width_end` wide.
    """
    return cf.dash(
        width=width,
        width_end=width_end,
        length=length,
        taper_length=taper_length,
        tip_length=tip_length,
        n_bezier_points=n_bezier_points,
        layer=layer,
    )
