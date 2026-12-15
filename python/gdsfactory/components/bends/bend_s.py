from collections.abc import Callable, Sequence
from typing import Any

import gdsfactory as gf
import gdsfactory.component_functions as cf

__all__ = ["bend_s", "bend_s_mode_converter", "bend_s_offset", "bezier"]


@gf.cell(symbol="sbend")
def bend_s(
    size: tuple[float, float] = (11.0, 1.8),
    npoints: int = 99,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
    width: float | None = None,
    allow_min_radius_violation: bool = False,
) -> gf.Component:
    """Return S bend with bezier curve.

    stores min_bend_radius property in self.info['min_bend_radius']
    min_bend_radius depends on height and length

    Args:
        size: in x and y direction.
        npoints: number of points.
        cross_section: spec.
        width: width to use. Defaults to cross_section.width.
        allow_min_radius_violation: bool.

    Notes:
        A cubic-Bezier S-bend over `size[0]`, offset by `size[1]`, leaving and
        arriving horizontally; a straight when `size[1]` is 0. `width` overrides the
        cross-section's.
    """
    return cf.bend_s(
        size=size,
        npoints=npoints,
        cross_section=cross_section,
        width=width,
        allow_min_radius_violation=allow_min_radius_violation,
        straight="straight",
    )


@gf.cell(symbol="sbend")
def bend_s_mode_converter(
    size: tuple[float, float] = (25.0, 3.0),
    npoints: int = 99,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
) -> gf.Component:
    """A `bend_s` 25 um long, offset by 3 um.

    Args:
        size: size in x and y.
        npoints: number of points.
        cross_section: spec.
    """
    return cf.bend_s_mode_converter(
        size=size, npoints=npoints, cross_section=cross_section, bend_s="bend_s"
    )


@gf.cell(symbol="sbend")
def bend_s_offset(
    offset: float = 40.0,
    radius: float | None = 0.0,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
    width: float | None = 0.0,
    p: float = 1,
    with_arc_floorplan: bool = False,
    npoints: int | None = 0,
    angular_step: float | None = None,
    with_euler: bool | None = None,
) -> gf.Component:
    """Return S bend made of two bends with a straight section.

    Args:
        offset: in um.
        radius: in um. if None, uses cross_section_radius.
        cross_section: spec.
        width: width to use. Defaults to cross_section.width.
        p: 1 means standard Euler bend. 0 means circular arc.
        with_arc_floorplan: if True the size of the bend will be adjusted to match an arc bend with the specified radius. If False: `radius` is the minimum radius of curvature.
        npoints: number of points.
        angular_step: If provided, determines the angular step (in degrees) between points. Mutually exclusive with npoints.
        with_euler: deprecated, use p=0 for circular arc instead.

    Notes:
        An S-bend of two Euler bends with a straight between them, offset by
        `offset`: `with_arc_floorplan` sizes the bend like an arc, `p` 1 is an
        Euler bend and `p` 0 a circular one. `angular_step` samples the bends.
    """
    return cf.bend_s_offset(
        offset=offset,
        radius=radius,
        cross_section=cross_section,
        width=width,
        p=p,
        with_arc_floorplan=with_arc_floorplan,
        npoints=npoints,
        angular_step=angular_step,
        with_euler=with_euler,
    )


@gf.cell(symbol="sbend")
def bezier(
    control_points: Sequence[tuple[float, float]] = (
        (0.0, 0.0),
        (5.0, 0.0),
        (5.0, 1.8),
        (10.0, 1.8),
    ),
    npoints: int = 201,
    with_manhattan_facing_angles: bool = True,
    start_angle: int | None = None,
    end_angle: int | None = None,
    cross_section: gf.cross_section.CrossSectionSpec | None = None,
    bend_radius_error_type: Any = None,
    allow_min_radius_violation: bool = False,
    width: float | None = None,
    width_function: Callable[[float], float]
    | dict[int, Callable[[float], float]]
    | None = None,
) -> gf.Component:
    """Returns Bezier bend.

    Args:
        control_points: list of points.
        npoints: number of points varying between 0 and 1.
        with_manhattan_facing_angles: bool.
        start_angle: optional start angle in deg.
        end_angle: optional end angle in deg.
        cross_section: spec.
        bend_radius_error_type: error type.
        allow_min_radius_violation: bool.
        width: width to use. Defaults to cross_section.width.
        width_function: optional main-strip width along the extruded path.

    Notes:
        A Bezier bend through `control_points` (gdsfactory9's `bezier`). The ends
        face `start_angle`/`end_angle`, derived from the control points when they
        are `None`; `crossing45` passes its own. `width_function`
        varies the core band's width along the path (gdsfactory9's
        `Path.extrude(width_function=...)`).
    """
    return cf.bezier(
        control_points=control_points,
        npoints=npoints,
        with_manhattan_facing_angles=with_manhattan_facing_angles,
        start_angle=start_angle,
        end_angle=end_angle,
        cross_section=cross_section,
        bend_radius_error_type=bend_radius_error_type,
        allow_min_radius_violation=allow_min_radius_violation,
        width=width,
        width_function=width_function,
    )
