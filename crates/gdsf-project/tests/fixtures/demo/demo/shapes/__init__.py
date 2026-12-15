"""Shapes component factories."""

from .bbox import bbox, bbox_to_points
from .C import C
from .circle import circle
from .circle_wave import circle_wave
from .compass import compass
from .cross import cross
from .dash import dash
from .ellipse import ellipse
from .fiducial_squares import fiducial_squares
from .fractal import fractal
from .L import L
from .nxn import nxn
from .pie_arc import pie_arc
from .rect_su_shape import rect_su_shape
from .rect_taper import rect_taper
from .rectangle import (
    grating_coupler_dual_pol_unit_cell,
    marker_te,
    marker_tm,
    rectangle,
    rectangles,
)
from .regular_polygon import hexagon, octagon, regular_polygon
from .rounded_rectangle import rounded_rectangle
from .star import star
from .torus import torus
from .torus_wave import torus_wave
from .triangles import (
    triangle,
    triangle2,
    triangle2_thin,
    triangle4,
    triangle4_thin,
    triangle_thin,
)

__all__ = [
    "C",
    "L",
    "bbox",
    "bbox_to_points",
    "circle",
    "circle_wave",
    "compass",
    "cross",
    "dash",
    "ellipse",
    "fiducial_squares",
    "fractal",
    "grating_coupler_dual_pol_unit_cell",
    "hexagon",
    "marker_te",
    "marker_tm",
    "nxn",
    "octagon",
    "pie_arc",
    "rect_su_shape",
    "rect_taper",
    "rectangle",
    "rectangles",
    "regular_polygon",
    "rounded_rectangle",
    "star",
    "torus",
    "torus_wave",
    "triangle",
    "triangle2",
    "triangle2_thin",
    "triangle4",
    "triangle4_thin",
    "triangle_thin",
]
