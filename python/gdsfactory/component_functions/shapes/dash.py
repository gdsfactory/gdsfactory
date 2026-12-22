"""shapes.dash: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import numpy as np

import gdsfactory as gf
import gdsfactory.typings as gt
from gdsfactory.component_functions.layers import get_layer

__all__ = ["dash"]


def _bezier3(
    px: list[float], py: list[float], n: int
) -> tuple[list[float], list[float]]:
    """gdsfactory9's `dash` cubic Bezier through four control points."""
    t = np.linspace(0, 1, n)
    x = (
        (1 - t) ** 3 * px[0]
        + 3 * (1 - t) ** 2 * t * px[1]
        + 3 * (1 - t) * t**2 * px[2]
        + t**3 * px[3]
    )
    y = (
        (1 - t) ** 3 * py[0]
        + 3 * (1 - t) ** 2 * t * py[1]
        + 3 * (1 - t) * t**2 * py[2]
        + t**3 * py[3]
    )
    return x.tolist(), y.tolist()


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
    W, Wend, L, Ltap, Lt = width, width_end, length, taper_length, tip_length
    alpha = np.pi / 2 - np.arctan((W - Wend) / (2 * Ltap))
    # The tip control points extend along the taper's tangent lines. Past
    # Wend / cos(alpha) the cubic's x coordinate turns back and the tip crosses
    # itself; at the limit its apex is a stationary cusp that collapses on the
    # 1 nm grid, so stop 5% short of it.
    cos_alpha, sin_alpha = float(np.cos(alpha)), float(np.sin(alpha))
    handle = min(Lt, 0.95 * Wend / max(abs(cos_alpha), np.finfo(float).eps))
    pxup, pyup = handle * cos_alpha, handle * sin_alpha
    curves = [
        ([-W / 2, -W / 2, -W / 2, -Wend / 2], [L / 3, L / 2, L / 2, L / 2 + Ltap]),
        (
            [-Wend / 2, -Wend / 2 + pxup, Wend / 2 - pxup, Wend / 2],
            [L / 2 + Ltap, L / 2 + Ltap + pyup, L / 2 + Ltap + pyup, L / 2 + Ltap],
        ),
        ([Wend / 2, W / 2, W / 2, W / 2], [L / 2 + Ltap, L / 2, L / 2, L / 3]),
        ([W / 2, W / 2, W / 2, Wend / 2], [-L / 3, -L / 2, -L / 2, -L / 2 - Ltap]),
        (
            [Wend / 2, Wend / 2 - pxup, -Wend / 2 + pxup, -Wend / 2],
            [-L / 2 - Ltap, -L / 2 - Ltap - pyup, -L / 2 - Ltap - pyup, -L / 2 - Ltap],
        ),
        ([-Wend / 2, -W / 2, -W / 2, -W / 2], [-L / 2 - Ltap, -L / 2, -L / 2, -L / 3]),
    ]
    points = []
    for px, py in curves:
        x, y = _bezier3(px, py, n_bezier_points)
        points += list(zip(x, y))
    c = gf.Component("dash")
    c.add_polygon(points, get_layer(layer))
    return c
