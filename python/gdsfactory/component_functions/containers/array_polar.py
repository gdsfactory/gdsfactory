"""containers.array_polar: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import gdsfactory as gf
import gdsfactory.typings as gt

__all__ = ["array_polar"]


def array_polar(
    component: gt.ComponentSpecOrComponent = "C",
    n_items: int = 6,
    radius: float = 50.0,
    start_angle: float = 0.0,
    end_angle: float = 360.0,
    rotate_items: bool = True,
    add_ports: bool = True,
) -> gf.Component:
    """Returns a polar/circular array of components.

    Places component refs at equal angular intervals around a circle.

    Args:
        component: component to replicate.
        n_items: number of items in the array.
        radius: radius of the circle.
        start_angle: starting angle in degrees.
        end_angle: ending angle in degrees.
        rotate_items: if True, rotate each item to point radially outward.
        add_ports: add ports from each element.

    Notes:
        `n_items` copies of `component` around a circle of `radius`, each turned
        to point outward (`rotate_items`), with `component`'s ports promoted
        (`add_ports`). gdsfactory9's default component is `C`; here it is a
        component-reference parameter.
    """

    component = gf.get_component(component)

    import math

    import numpy as np

    c = gf.Component("array_polar")
    angles = np.linspace(
        start_angle, end_angle, n_items, endpoint=abs(end_angle - start_angle) < 360.0
    )
    for i, angle_deg in enumerate(angles.tolist()):
        radians = math.radians(angle_deg)
        ref = c << component
        if rotate_items:
            ref.rotate(angle_deg)
        ref.move((radius * math.cos(radians), radius * math.sin(radians)))
        if add_ports:
            for port in component.ports:
                c.add_port(f"{port.name}_{i + 1}", port=ref[port.name])
    if add_ports:
        for name in c.ports.names():
            c.add_pin(name, [name])
    return c
