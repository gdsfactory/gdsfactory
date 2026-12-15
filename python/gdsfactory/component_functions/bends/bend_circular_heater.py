"""bends.bend_circular_heater: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import gdsfactory as gf
import gdsfactory.typings as gt
from gdsfactory.component_functions import _geometry as geometry
from gdsfactory.component_functions.layers import get_layer
from gdsfactory.component_functions.tapers._helpers import core
from gdsfactory.cross_section.utils import validate_radius

__all__ = ["bend_circular_heater"]


def bend_circular_heater(
    radius: float | None = 10.0,
    angle: float = 90.0,
    npoints: int | None = 0,
    heater_to_wg_distance: float = 1.2,
    heater_width: float = 0.5,
    layer_heater: gt.LayerSpec = "HEATER",
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
    allow_min_radius_violation: bool = False,
) -> gf.Component:
    """Creates an arc of arclength `theta` starting at angle `start_angle`.

    Args:
        radius: in um. Defaults to cross_section.radius.
        angle: angle of arc (degrees).
        npoints: Number of points used per 360 degrees.
        heater_to_wg_distance: in um.
        heater_width: in um.
        layer_heater: for heater.
        cross_section: specification (CrossSection, string, CrossSectionFactory dict).
        allow_min_radius_violation: if True allows radius to be smaller than cross_section radius.

    Notes:
        A `bend_circular` with a heater strip `heater_to_wg_distance` from
        the core on each side.
    """
    cross_section = gf.get_cross_section(cross_section)
    if not allow_min_radius_violation:
        validate_radius(cross_section, radius)
    _, width = core(cross_section)
    offset = heater_to_wg_distance + width / 2
    heater = get_layer(layer_heater)
    sides = gf.CrossSection(
        "bend_circular_heater",
        [
            (heater, offset - heater_width / 2, offset + heater_width / 2),
            (heater, -offset - heater_width / 2, -offset + heater_width / 2),
        ],
        domain="unspecified",
    )
    c = gf.Component("bend_circular_heater")
    points = geometry.arc(radius, angle, npoints or None)
    geometry.sweep(c, points, cross_section, 0, angle)
    geometry.sweep(c, points, sides, 0, angle, ports=None)
    return c
