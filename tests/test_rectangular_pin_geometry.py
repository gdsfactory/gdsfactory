"""Rectangular markers encode a port's location, not just its width."""

from math import cos, radians, sin

import gdsfactory as gf
import numpy as np
import pytest


@pytest.mark.parametrize("angle", [0, 90, 180, 270, 45])
@pytest.mark.parametrize("inside", [False, True])
def test_marker_follows_port_frame(angle: int, inside: bool) -> None:
    component = gf.Component()
    marker = (7, 2)
    origin = (4.0, -3.0)
    port = component.add_port(
        "test", center=origin, orientation=angle, width=0.6, layer=(1, 0)
    )
    draw = (
        gf.add_pins.add_pin_rectangle_inside
        if inside
        else gf.add_pins.add_pin_rectangle
    )
    draw(component, port, pin_length=0.24, layer=marker, layer_label=None)
    (polygon,) = component.get_polygons(by="tuple", layers=[marker])[marker]
    points = np.asarray(polygon) - origin
    u = np.array([cos(radians(angle)), sin(radians(angle))])
    along = points @ u
    across = points @ np.array([-u[1], u[0]])
    # Projecting snapped vertices back into the port frame costs at most a dbu.
    assert (along.min(), along.max()) == pytest.approx(
        (-0.24, 0) if inside else (-0.12, 0.12), abs=0.001
    )
    assert (across.min(), across.max()) == pytest.approx((-0.3, 0.3), abs=0.001)
    # Four correct extrema do not rule out a self-crossing bow tie.
    x, y = points.T
    area = abs(x @ np.roll(y, 1) - y @ np.roll(x, 1)) / 2
    assert area == pytest.approx(0.24 * 0.6, abs=0.001)


def test_inside_marker_readback_after_rotation() -> None:
    component = gf.Component()
    ref = component << gf.c.straight(length=8, width=0.6)
    ref.rotate(90)
    ref.move((3, 2))
    for port in ref.ports:
        gf.add_pins.add_pin_rectangle_inside(
            component, port, pin_length=0.24, layer=(7, 2), layer_label=None
        )
    gf.add_ports.add_ports_from_markers_inside(
        component, pin_layer=(7, 2), port_layer=(1, 0)
    )
    assert sorted(
        (tuple(p.center), p.orientation, p.width) for p in component.ports
    ) == [
        ((3, 2), 270, 0.6),
        ((3, 10), 90, 0.6),
    ]
