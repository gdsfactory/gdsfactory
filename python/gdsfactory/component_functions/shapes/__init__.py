"""Shapes component factories."""

from __future__ import annotations

from typing import TYPE_CHECKING

from gdsfactory._lazy import _lazy_getattr, _lazy_package

if TYPE_CHECKING:
    from .bbox import bbox as bbox
    from .bbox import bbox_to_points as bbox_to_points
    from .C import C as C
    from .circle import circle as circle
    from .circle_wave import circle_wave as circle_wave
    from .compass import compass as compass
    from .cross import cross as cross
    from .dash import dash as dash
    from .ellipse import ellipse as ellipse
    from .fiducial_squares import fiducial_squares as fiducial_squares
    from .fractal import fractal as fractal
    from .L import L as L
    from .nxn import nxn as nxn
    from .pie_arc import pie_arc as pie_arc
    from .rect_su_shape import rect_su_shape as rect_su_shape
    from .rect_taper import rect_taper as rect_taper
    from .rectangle import (
        grating_coupler_dual_pol_unit_cell as grating_coupler_dual_pol_unit_cell,
    )
    from .rectangle import marker_te as marker_te
    from .rectangle import marker_tm as marker_tm
    from .rectangle import rectangle as rectangle
    from .rectangle import rectangles as rectangles
    from .regular_polygon import hexagon as hexagon
    from .regular_polygon import octagon as octagon
    from .regular_polygon import regular_polygon as regular_polygon
    from .rounded_rectangle import rounded_rectangle as rounded_rectangle
    from .star import star as star
    from .torus import torus as torus
    from .torus_wave import torus_wave as torus_wave
    from .triangles import triangle as triangle
    from .triangles import triangle2 as triangle2
    from .triangles import triangle2_thin as triangle2_thin
    from .triangles import triangle4 as triangle4
    from .triangles import triangle4_thin as triangle4_thin
    from .triangles import triangle_thin as triangle_thin

    def __getattr__(name: str) -> object: ...


_MODULES = ()

# fmt: off
_EXPORTS = {
    "C": "C",
    "L": "L",
    "bbox": "bbox",
    "bbox_to_points": "bbox",
    "circle": "circle",
    "circle_wave": "circle_wave",
    "compass": "compass",
    "cross": "cross",
    "dash": "dash",
    "ellipse": "ellipse",
    "fiducial_squares": "fiducial_squares",
    "fractal": "fractal",
    "grating_coupler_dual_pol_unit_cell": "rectangle",
    "hexagon": "regular_polygon",
    "marker_te": "rectangle",
    "marker_tm": "rectangle",
    "nxn": "nxn",
    "octagon": "regular_polygon",
    "pie_arc": "pie_arc",
    "rect_su_shape": "rect_su_shape",
    "rect_taper": "rect_taper",
    "rectangle": "rectangle",
    "rectangles": "rectangle",
    "regular_polygon": "regular_polygon",
    "rounded_rectangle": "rounded_rectangle",
    "star": "star",
    "torus": "torus",
    "torus_wave": "torus_wave",
    "triangle": "triangles",
    "triangle2": "triangles",
    "triangle2_thin": "triangles",
    "triangle4": "triangles",
    "triangle4_thin": "triangles",
    "triangle_thin": "triangles",
}
# fmt: on

if not TYPE_CHECKING:

    @_lazy_package
    def __getattr__(name: str) -> object:
        return _lazy_getattr(__name__, globals(), _EXPORTS, _MODULES, name)


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_EXPORTS) | set(_MODULES))


__all__ = [*_EXPORTS]
