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
    parts = [np.array([[0.0, 0.0]])]
    heading = 0.0

    def append(segment: np.ndarray) -> None:
        """`segment` points, drawn from the origin heading +x, turned to begin
        at the running `heading` and moved to the path's end."""
        turn = math.radians(heading)
        cos, sin = math.cos(turn), math.sin(turn)
        x0, y0 = segment[0]
        end = parts[-1][-1]
        dx = end[0] - (x0 * cos - y0 * sin)
        dy = end[1] - (x0 * sin + y0 * cos)
        x, y = segment[1:].T
        parts.append(np.column_stack((x * cos - y * sin + dx, x * sin + y * cos + dy)))

    append(np.asarray(geometry.straight_points(tail), dtype=float))
    heading -= 90.0  # gdsfactory drops the tail's heading to the arc's start
    for i in range(turns * 2):
        append(geometry.arc_array(outer_diameter / 2 - (pitch + width) * i / 2, 180))
        heading += 180.0
    heading += 90.0
    append(np.asarray(geometry.straight_points(tail), dtype=float))
    points = np.concatenate(parts)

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

    c.add_port("e1", *points[0], port_angle(boundary_angle(0) + 180), cross_section)
    c.add_port(
        "e2", *points[-1], port_angle(boundary_angle(len(points) - 1)), cross_section
    )
    c.info["length"] = geometry.path_length(points)
    return c
