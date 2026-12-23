"""tapers.taper_meander: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import math
from collections.abc import Sequence

import numpy as np

import gdsfactory as gf
import gdsfactory.typings as gt
from gdsfactory.component_functions._geometry import arc, sweep
from gdsfactory.component_functions.layers import get_layer

__all__ = [
    "MEANDER_W",
    "MEANDER_X",
    "taper_meander",
    "taper_meander_arc",
    "taper_meander_section",
]

# gdsfactory's default taper profile for `taper_meander`: widths at positions.
MEANDER_X = (1, 10, 20, 30, 40, 50)


MEANDER_W = (1, 5, 10, 5, 2, 1)


def _meander_width(x: float) -> float:
    return float(np.interp(x, MEANDER_X, MEANDER_W))


def _snap_width(width: float) -> float:
    """A port width snapped to an even number of database units."""
    return round(width / 0.002) * 0.002


def taper_meander_section(
    x_start: float = 1.0,
    x_end: float = 11.0,
    num_pts: int = 30,
    layer: gt.LayerSpec = "WG",
    x_taper: Sequence[float] | None = None,
    w_taper: Sequence[float] | None = None,
) -> gf.Component:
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
    c = gf.Component("taper_meander_section")
    lay = get_layer(layer)
    xdata = MEANDER_X if x_taper is None else tuple(x_taper)
    wdata = MEANDER_W if w_taper is None else tuple(w_taper)
    x = np.linspace(0, x_end - x_start, num_pts)
    widths = np.linspace(
        float(np.interp(x_start, xdata, wdata)),
        float(np.interp(x_end, xdata, wdata)),
        num_pts,
    )
    xs = np.concatenate([x, x[::-1]]).tolist()
    ys = np.concatenate([widths / 2, -widths[::-1] / 2]).tolist()
    c.add_polygon(list(zip(xs, ys)), lay)
    c.add_port("o1", 0, 0, 180, gf.rect(lay, _snap_width(widths[0])))
    c.add_port("o2", x_end - x_start, 0, 0, gf.rect(lay, _snap_width(widths[-1])))
    return c


def taper_meander_arc(
    radius: float = 10.0,
    width1: float = 1.0,
    width2: float = 2.0,
    theta: float = 45.0,
    angle_resolution: float = 2.5,
    layer: gt.LayerSpec = "WG",
) -> gf.Component:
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
    c = gf.Component("taper_meander_arc")
    lay = get_layer(layer)
    w1, w2 = _snap_width(width1), _snap_width(width2)
    points = arc(radius, theta, math.ceil(abs(theta / angle_resolution)) + 1)
    sweep(
        c,
        points,
        gf.CrossSection(
            "taper_meander_arc", [(lay, -w1 / 2, w1 / 2)], domain="unspecified"
        ),
        0,
        theta,
        ports=None,
    )
    xs, ys = [p[0] for p in points], [p[1] for p in points]
    c.add_port("o1", 0, 0, 180, gf.rect(lay, w1))
    c.add_port(
        "o2",
        (min(xs) + max(xs)) / 2,
        (min(ys) + max(ys)) / 2,
        (theta + 90) % 360,
        gf.rect(lay, w2),
    )
    return c


def taper_meander(
    x_taper: tuple[float, ...] | None = None,
    w_taper: tuple[float, ...] | None = None,
    meander_length: float = 1000.0,
    spacing_factor: float = 3.0,
    min_spacing: float = 0.5,
    layer: gt.LayerSpec = "WG",
    *,
    taper_meander_arc: gt.ComponentSpecOrComponent,
    taper_meander_section: gt.ComponentSpecOrComponent,
) -> gf.Component:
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
    xdata = MEANDER_X if x_taper is None else tuple(x_taper)
    wdata = MEANDER_W if w_taper is None else tuple(w_taper)

    def taper_width(x: float) -> float:
        return float(np.interp(x, xdata, wdata))

    c = gf.Component("taper_meander")
    x1 = min(xdata)
    x2 = x1 + meander_length
    section = c << gf.get_cell(taper_meander_section)(
        x_start=x1, x_end=x2, num_pts=50, layer=layer, x_taper=xdata, w_taper=wdata
    )
    c.add_port("o1", port=section["o1"])
    direction = -1
    while x2 < max(xdata):
        width = taper_width(x2)
        radius = max(spacing_factor * width, min_spacing)
        arc_length = math.pi * radius
        turn = c << gf.get_cell(taper_meander_arc)(
            radius=radius,
            width1=width,
            width2=taper_width(x2 + arc_length),
            theta=180 * direction,
            layer=layer,
        )
        turn.connect("o1", section["o2"])
        direction = -direction
        x1 = x2 + arc_length
        x2 = x1 + meander_length
        section = (
            c
            << gf.get_cell(taper_meander_section)(
                x_start=x1,
                x_end=x2,
                num_pts=30,
                layer=layer,
                x_taper=xdata,
                w_taper=wdata,
            )
        ).connect("o1", turn["o2"])
    c.add_port("o2", port=section["o2"])
    return c
