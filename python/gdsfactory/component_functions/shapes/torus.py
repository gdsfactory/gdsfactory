"""shapes.torus: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import math

import gdsfactory as gf
import gdsfactory.typings as gt
from gdsfactory.component_functions._geometry import linspace
from gdsfactory.component_functions.layers import get_layer

__all__ = ["torus"]


def torus(
    inner_radius: float = 5.0,
    outer_radius: float = 10.0,
    start_angle: float = 0.0,
    end_angle: float = 360.0,
    angle_resolution: float = 2.5,
    layer: gt.LayerSpec = "WG",
    port_type: str | None = None,
) -> gf.Component:
    """Returns a torus (annular sector / ring sector) centered at origin.

    Args:
        inner_radius: inner radius.
        outer_radius: outer radius.
        start_angle: start angle in degrees.
        end_angle: end angle in degrees.
        angle_resolution: degrees per arc point.
        layer: layer spec.
        port_type: None, optical, or electrical.

    Notes:
        A ring (or a ring sector) as one polygon: the outer arc, then the inner
        arc back, which closes a full ring with a zero-width seam.
    """
    if inner_radius < 0:
        raise ValueError(f"inner_radius={inner_radius} must be >= 0")
    if outer_radius <= inner_radius:
        raise ValueError("outer_radius must be > inner_radius")
    c = gf.Component("torus")
    sweep = end_angle - start_angle
    num = max(int(abs(sweep) / angle_resolution), 2) + 1
    theta = linspace(math.radians(start_angle), math.radians(end_angle), num)
    outer = [(outer_radius * math.cos(t), outer_radius * math.sin(t)) for t in theta]
    inner = [
        (inner_radius * math.cos(t), inner_radius * math.sin(t))
        for t in reversed(theta)
    ]
    lay = get_layer(layer)
    c.add_polygon(outer + inner, lay)
    if port_type and abs(sweep) < 360:
        channel = outer_radius - inner_radius
        mid_r = (inner_radius + outer_radius) / 2
        prefix = "o" if port_type == "optical" else "e"
        c.add_port(
            f"{prefix}1",
            mid_r * math.cos(math.radians(start_angle)),
            mid_r * math.sin(math.radians(start_angle)),
            start_angle + 90,
            gf.rect(lay, channel),
            port_type=port_type,
        )
        c.add_port(
            f"{prefix}2",
            mid_r * math.cos(math.radians(end_angle)),
            mid_r * math.sin(math.radians(end_angle)),
            end_angle - 90,
            gf.rect(lay, channel),
            port_type=port_type,
        )
        names = [f"{prefix}1", f"{prefix}2"]
        from gdsfactory.component_functions._geometry import auto_rename_ports

        auto_rename_ports(
            c,
            names if port_type == "optical" else [],
            names if port_type != "optical" else [],
        )
        if port_type == "electrical":
            c.add_pin("pad", [f"e{index}" for index in (1, 2)])
    return c
