"""Shapes component factories."""

from __future__ import annotations

from typing import TYPE_CHECKING

from gdsfactory._lazy import _lazy_getattr, _lazy_package

if TYPE_CHECKING:
    from gdsfactory._cell import _Cell

    from .bbox import bbox_to_points as bbox_to_points

    def __getattr__(name: str) -> _Cell[...]: ...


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
