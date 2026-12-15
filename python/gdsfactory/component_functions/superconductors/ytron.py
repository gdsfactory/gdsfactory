"""superconductors.ytron: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import numpy as np

import gdsfactory as gf
import gdsfactory.typings as gt
from gdsfactory.component_functions.layers import get_layer

__all__ = ["ytron_round"]


def ytron_round(
    rho: float = 1.0,
    arm_lengths: tuple[float, float] = (500.0, 300.0),
    source_length: float = 500.0,
    arm_widths: tuple[float, float] = (200.0, 200.0),
    theta: float = 2.5,
    theta_resolution: float = 10.0,
    layer: gt.LayerSpec = "WG",
) -> gf.Component:
    """Ytron structure for superconducting nanowires.

    McCaughan, A. N., Abebe, N. S., Zhao, Q.-Y. & Berggren, K. K.
    Using Geometry To Sense Current. Nano Lett. 16, 7626-7631 (2016).
    <http://dx.doi.org/10.1021/acs.nanolett.6b03593>

    Args:
        rho: Radius of curvature of ytron intersection point.
        arm_lengths: Lengths of the left and right arms of the yTron, respectively.
        source_length: Length of the source of the yTron.
        arm_widths: Widths of the left and right arms of the yTron, respectively.
        theta: Angle between the two yTron arms.
        theta_resolution: Angle resolution for curvature of ytron intersection point.
        layer: Specific layer(s) to put polygon geometry on.

    Returns:
        Component containing a yTron geometry.

    Notes:
        A yTron: two arms meeting at a round junction of radius `rho` above a
        source; ports `left`, `right` and `source`. `arm_lengths`/`arm_widths` are
        `(left, right)`.
    """
    arm_length_left, arm_length_right = arm_lengths
    arm_width_left, arm_width_right = arm_widths
    theta = np.radians(theta)
    resolution = np.radians(theta_resolution)
    angles = np.linspace(
        -(np.pi - theta), -theta, int((np.pi - 2 * theta) / resolution) + 2
    )
    xc, yc = rho * np.cos(theta), rho * np.sin(theta)
    lx, ly = arm_length_left * np.sin(theta), arm_length_left * np.cos(theta)
    rx, ry = arm_length_right * np.sin(theta), arm_length_right * np.cos(theta)
    wl, wr = arm_width_left, arm_width_right
    xpts = (rho * np.cos(angles)).tolist() + [
        xc + rx,
        xc + rx + wr,
        xc + wr,
        xc + wr,
        0,
        -(xc + wl),
        -(xc + wl),
        -(xc + lx + wl),
        -(xc + lx),
    ]
    ypts = (rho * np.sin(angles) + rho).tolist() + [
        yc + ry,
        yc + ry,
        yc,
        yc - source_length,
        yc - source_length,
        yc - source_length,
        yc,
        yc + ly,
        yc + ly,
    ]
    c = gf.Component("ytron_round")
    lay = get_layer(layer)
    c.add_polygon([(float(x), float(y)) for x, y in zip(xpts, ypts)], lay)
    c.add_port("left", float(-(xc + lx + wl / 2)), float(yc + ly), 90, gf.rect(lay, wl))
    c.add_port("right", float(xc + rx + wr / 2), float(yc + ry), 90, gf.rect(lay, wr))
    c.add_port(
        "source",
        float((wr - wl) / 2),
        float(-source_length + yc),
        270,
        gf.rect(lay, float(wl + wr + 2 * xc)),
    )
    return c
