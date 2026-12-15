import math
import gdsfactory as gf
import numpy as np
from gdsfactory.component_functions._geometry import arc, sweep
from gdsfactory.component_functions.layers import get_layer
import gdsfactory.component_functions as cf

from gdsfactory.component_functions.tapers.taper_meander import (
    MEANDER_X,
    MEANDER_W,
    _meander_width,
    _snap_width,
)


@gf.cell(symbol="taper")
def taper_meander_section(
    x_start=1.0, x_end=11.0, num_pts=30, layer="WG", x_taper=None, w_taper=None
):
    """One straight section of `taper_meander`: `x_taper`/`w_taper`'s widths
    from `x_start` to `x_end`, linearly (the default profile when unset), laid
    from the origin.

    Args:
        x_start: start of the section in x.
        x_end: end of the section in x.
        num_pts: number of points.
        layer: layer to draw on.
        x_taper: x positions of the width profile.
        w_taper: widths at `x_taper`.
    """
    return cf.taper_meander_section(
        x_start=x_start,
        x_end=x_end,
        num_pts=num_pts,
        layer=layer,
        x_taper=x_taper,
        w_taper=w_taper,
    )


@gf.cell(symbol="taper-arc")
def taper_meander_arc(
    radius=10.0, width1=1.0, width2=2.0, theta=45.0, angle_resolution=2.5, layer="WG"
):
    """One turn of `taper_meander`: an arc of `width1` through `theta`.
    As gdsfactory9's, `o2` sits at the centre of the arc's bounding box and
    faces `theta + 90` degrees, and has width `width2`.

    Args:
        radius: radius of the arc.
        width1: width at the start.
        width2: width at the end.
        theta: angle of the turn in degrees.
        angle_resolution: degrees per point.
        layer: layer to draw on.
    """
    return cf.taper_meander_arc(
        radius=radius,
        width1=width1,
        width2=width2,
        theta=theta,
        angle_resolution=angle_resolution,
        layer=layer,
    )


@gf.cell(symbol="taper")
def taper_meander(
    x_taper=None,
    w_taper=None,
    meander_length=1000.0,
    spacing_factor=3.0,
    min_spacing=0.5,
    layer="WG",
):
    """Create a meander from arrays of x-positions and widths.

    Typically used for creating meandered tapers.

    Args:
        x_taper: The x-coordinates of the data points, must be increasing.
        w_taper: The widths at each x-coordinate, same length as x_taper.
        meander_length: Length of each section of the meander.
        spacing_factor: Multiplicative spacing factor between adjacent meanders.
        min_spacing: Minimum spacing between adjacent meanders.
        layer: Specific layer(s) to put polygon geometry on.

    Returns:
        Component containing the meandered taper.

    Notes:
        A long taper following `x_taper`/`w_taper`'s width profile (widths 1, 5,
        10, 5, 2, 1 at x 1 to 50 when unset), folded into straight sections of
        `meander_length` joined by `taper_meander_arc`s.
    """
    return cf.taper_meander(
        x_taper=x_taper,
        w_taper=w_taper,
        meander_length=meander_length,
        spacing_factor=spacing_factor,
        min_spacing=min_spacing,
        layer=layer,
        taper_meander_arc="taper_meander_arc",
        taper_meander_section="taper_meander_section",
    )
