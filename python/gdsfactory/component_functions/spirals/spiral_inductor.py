"""spirals.spiral_inductor: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import math

import numpy as np

import gdsfactory as gf
import gdsfactory.typings as gt
from gdsfactory.component_functions import _geometry as geometry
from gdsfactory.component_functions.layers import get_layer

__all__ = ["CHUNK", "spiral_inductor"]

# A whole spiral is one polygon far past the GDSII record's 65531-byte body, so
# the band is drawn in chunks that share each joint's cap angle: the same angle
# at a boundary makes the two square caps coincide, so the union is the band.
CHUNK = 2000


def spiral_inductor(
    width: float = 3.0,
    pitch: float = 3.0,
    turns: int = 16,
    outer_diameter: float = 800,
    tail: float = 50.0,
    layer: gt.LayerSpec = "M1",
) -> gf.Component:
    """Polygonal spiral inductor.

    Args:
        width: Metal trace width in micrometers.
        pitch:
        turns:
        outer_diameter:
        tail:
        layer:

    Returns:
        Component with 2 RF ports:
          P1  ->  entry terminal  (layer_winding)
          P2  ->  exit terminal   (layer_underpass)

    Notes:
        A spiral inductor: a `tail` lead, `2 * turns` semicircles whose radius
        shrinks by `(pitch + width) / 2` each turn, and a closing `tail`; ports
        `e1` and `e2`.
    """
    cross_section = gf.rect(get_layer(layer), width)
    radii = [outer_diameter / 2 - (pitch + width) * i / 2 for i in range(turns * 2)]
    arc_npoints = [geometry.bend_npoints(180, radius) for radius in radii]
    points = np.empty((3 + sum(npoints - 1 for npoints in arc_npoints), 2))
    points[0] = (0.0, 0.0)
    count = 1
    heading = 0.0

    def append(segment: np.ndarray) -> None:
        """`segment` points, drawn from the origin heading +x, turned to begin
        at the running `heading` and moved to the path's end."""
        nonlocal count
        turn = math.radians(heading)
        cos, sin = math.cos(turn), math.sin(turn)
        x0, y0 = segment[0]
        rotated_x, rotated_y = x0 * cos - y0 * sin, x0 * sin + y0 * cos
        dx = points[count - 1, 0] - rotated_x
        dy = points[count - 1, 1] - rotated_y
        n = len(segment) - 1
        if n:
            sx, sy = segment[1:, 0], segment[1:, 1]
            points[count : count + n, 0] = sx * cos - sy * sin + dx
            points[count : count + n, 1] = sx * sin + sy * cos + dy
            count += n

    tail_points = np.asarray(geometry.straight_points(tail), dtype=float)
    append(tail_points)
    heading -= 90.0  # gdsfactory drops the tail's heading to the arc's start
    low = math.radians(-90)
    high = math.radians(90)
    for radius, npoints in zip(radii, arc_npoints):
        t = np.linspace(low, high, npoints)
        segment = np.column_stack((radius * np.cos(t), radius * (np.sin(t) + 1)))
        append(segment)
        heading += 180.0
    heading += 90.0
    append(tail_points)

    def segment_angle(first: np.ndarray, second: np.ndarray) -> float:
        return math.degrees(math.atan2(second[1] - first[1], second[0] - first[0]))

    def boundary_angle(index: int) -> float:
        """The heading a chunk's cap at `index` is square to: its incoming
        tangent, or the outgoing one at the path's first point."""
        if index == 0:
            return segment_angle(points[0], points[1])
        return segment_angle(points[index - 1], points[index])

    c = gf.Component("spiral_inductor")
    for start in range(0, len(points) - 1, CHUNK):
        piece = points[start : start + CHUNK + 1]
        if len(piece) < 2:
            continue
        geometry.sweep(
            c,
            piece,
            cross_section,
            boundary_angle(start),
            boundary_angle(start + len(piece) - 1),
            ports=None,
        )

    def port_angle(degrees: float) -> float:
        """The closing tangent is exactly +x but the accumulated heading leaves
        a float residue, which `% 360` turns into ~360: snap the noise away."""
        return round(degrees, 9) % 360

    c.add_port(
        "e1",
        float(points[0, 0]),
        float(points[0, 1]),
        port_angle(boundary_angle(0) + 180),
        cross_section,
    )
    c.add_port(
        "e2",
        float(points[-1, 0]),
        float(points[-1, 1]),
        port_angle(boundary_angle(len(points) - 1)),
        cross_section,
    )
    c.info["length"] = geometry.path_length(points)
    return c
