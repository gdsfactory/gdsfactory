"""mems.gear: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import numpy as np

import gdsfactory as gf
import gdsfactory.typings as gt
from gdsfactory.component_functions.layers import get_layer

__all__ = ["gear"]


def gear(
    n_teeth: int = 20,
    module_size: float = 2.0,
    pressure_angle: float = 20.0,
    hub_radius: float | None = 0.0,
    hub_hole_radius: float = 0.0,
    layer: gt.LayerSpec = "WG",
) -> gf.Component:
    """Returns a gear with simplified trapezoidal teeth.

    Args:
        n_teeth: number of teeth.
        module_size: gear module (pitch diameter / number of teeth).
        pressure_angle: pressure angle in degrees.
        hub_radius: radius of the central hub disc. Defaults to root_radius * 0.6.
        hub_hole_radius: radius of a center hole (0 to disable).
        layer: layer spec.

    Notes:
        A spur gear of `n_teeth` trapezoidal teeth over a hub disk (`hub_radius`
        0 means 0.6 of the root radius).
    """
    c = gf.Component("gear")
    lay = get_layer(layer)
    pitch_radius = n_teeth * module_size / 2
    outer_radius = pitch_radius + module_size
    root_radius = pitch_radius - 1.25 * module_size
    hub_radius = hub_radius or root_radius * 0.6
    pa = np.radians(pressure_angle)
    angular_pitch = 2 * np.pi / n_teeth
    tip_half = angular_pitch / 4 - np.tan(pa) * module_size / pitch_radius
    root_half = angular_pitch / 4 + np.tan(pa) * 1.25 * module_size / pitch_radius
    points = []
    for i in range(n_teeth):
        theta = i * angular_pitch
        for r, a in (
            (root_radius, theta - root_half),
            (outer_radius, theta - tip_half),
            (outer_radius, theta + tip_half),
            (root_radius, theta + root_half),
        ):
            points.append((float(r * np.cos(a)), float(r * np.sin(a))))
    c.add_polygon(points, lay)
    for radius in (hub_radius, hub_hole_radius):
        if radius > 0:
            angles = np.linspace(0, 2 * np.pi, 64, endpoint=False)
            c.add_polygon(
                list(
                    zip(
                        (radius * np.cos(angles)).tolist(),
                        (radius * np.sin(angles)).tolist(),
                    )
                ),
                lay,
            )
    return c
