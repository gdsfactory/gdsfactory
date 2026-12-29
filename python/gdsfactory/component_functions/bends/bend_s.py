"""bends.bend_s: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import math
from collections.abc import Callable, Sequence

import numpy as np

import gdsfactory as gf
import gdsfactory.typings as gt
from gdsfactory.component_functions import _geometry as geometry
from gdsfactory.component_functions import _numerics
from gdsfactory.component_functions._profile import resolve_profile
from gdsfactory.component_functions.tapers._helpers import core
from gdsfactory.cross_section.utils import validate_radius

__all__ = ["bend_s", "bend_s_mode_converter", "bend_s_offset", "bezier"]


def bend_s(
    size: tuple[float, float] = (11.0, 1.8),
    npoints: int = 99,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
    width: float | None = None,
    allow_min_radius_violation: bool = False,
    *,
    straight: gt.ComponentSpecOrComponent,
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
    size_x, size_y = size
    if width is not None:
        from gdsfactory.cross_section import with_width

        cross_section = with_width(gf.get_cross_section(cross_section), width)
    else:
        cross_section = gf.get_cross_section(cross_section)
    if size_y == 0:
        c = gf.Component("bend_s")
        wg = c << gf.get_cell(straight)(length=size_x, cross_section=cross_section)
        c.add_ports(wg.ports)
        c.info["length"] = size_x
        return c
    c = gf.Component("bend_s")
    control = ((0, 0), (size_x / 2, 0), (size_x / 2, size_y), (size_x, size_y))
    points = geometry.bezier(control, npoints)
    start_angle = math.degrees(
        math.atan2(control[1][1] - control[0][1], control[1][0] - control[0][0])
    )
    end_angle = math.degrees(
        math.atan2(control[3][1] - control[2][1], control[3][0] - control[2][0])
    )
    geometry.sweep(c, points, cross_section, start_angle, end_angle)
    c.info["length"] = round(geometry.path_length(points), 3)
    # gdsfactory carries the Bezier's minimum bend radius (snapped to grid)
    # and its end angles in `info`.
    import numpy as np

    from gdsfactory.functions import curvature
    from gdsfactory.snap import snap_to_grid

    t = np.linspace(0, 1, len(points))
    curv = curvature(points, t)
    peak = float(np.max(np.abs(curv))) if len(curv) else 0.0
    min_bend_radius = (
        float("inf") if peak == 0 else float(snap_to_grid(float(1 / peak)))
    )
    # `info` holds finite numbers only, and a straight has no bend to record.
    if peak:
        c.info["min_bend_radius"] = min_bend_radius
    c.info["start_angle"] = float(
        np.degrees(np.arctan2(points[1][1] - points[0][1], points[1][0] - points[0][0]))
    )
    c.info["end_angle"] = float(
        np.degrees(
            np.arctan2(points[-1][1] - points[-2][1], points[-1][0] - points[-2][0])
        )
    )
    if not allow_min_radius_violation:
        validate_radius(cross_section, min_bend_radius)
    return c


def bend_s_mode_converter(
    size: tuple[float, float] = (25.0, 3.0),
    npoints: int = 99,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
    *,
    bend_s: gt.ComponentSpecOrComponent,
) -> gf.Component:
    """A `bend_s` 25 um long, offset by 3 um.

    Args:
        size: size in x and y.
        npoints: number of points.
        cross_section: spec.
    """
    size_x, size_y = size
    cross_section = gf.get_cross_section(cross_section)
    c = gf.Component("bend_s_mode_converter")
    c.add_ports(
        (
            c
            << gf.get_cell(bend_s)(
                size=(size_x, size_y), npoints=npoints, cross_section=cross_section
            )
        ).ports
    )
    # gdsfactory flattens here, so the netlist records no instances.
    c.flatten()
    return c


def _euler_displacement(radius: float, angle: float, p: float, use_eff: bool) -> float:
    """The y extent of an Euler bend of `angle` degrees (gdsfactory9's
    `gf.path.euler(...).ysize`), for inverting an S-bend's jog."""
    points = geometry.euler(radius, angle, p, use_eff)
    ys = [y for _, y in points]
    return max(ys) - min(ys)


def _sbend_angle_middle_length(
    jog: float, radius: float, p: float = 1, use_eff: bool = False
) -> tuple[float, float]:
    """The Euler bend angle and middle straight an S-bend needs for `jog`:
    gdsfactory9's `_get_euler_sbend_angle_middle_length_from_jog`, with the
    bounded Brent minimization over its displacement."""
    full = _euler_displacement(radius, 90.0, p, use_eff)
    if jog <= full:
        objective = lambda theta: (
            (_euler_displacement(radius, theta, p, use_eff) - jog) ** 2
        )
        angle, _ = _numerics.minimize_scalar_bounded(objective, (1.0, 90.0))
        return float(angle), 0.0
    return 90.0, 2 * jog - 2 * full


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
    if with_euler is not None:
        import warnings

        warnings.warn(
            "with_euler is deprecated. Use p=0 for a circular arc and p=1 for an Euler bend.",
            DeprecationWarning,
            stacklevel=2,
        )
        if not with_euler:
            p = 0
    cross_section = gf.get_cross_section(cross_section)
    if width:
        cross_section = gf.CrossSection(
            cross_section.name,
            [(core(cross_section)[0], -width / 2, width / 2)],
            radius_min=cross_section.radius_min,
            domain=cross_section.domain,
        )
    radius = radius or 10.0
    # gdsfactory enforces the profile's minimum on the resolved radius here.
    validate_radius(cross_section, radius)
    angle, middle_length = _sbend_angle_middle_length(
        abs(offset) / 2, radius, p, with_arc_floorplan
    )
    angle = math.copysign(angle, offset)

    def euler_points(sign: float) -> list[tuple[float, float]] | np.ndarray:
        if angular_step is not None:
            return gf.path.euler(
                radius=radius,
                angle=sign,
                p=p,
                use_eff=with_arc_floorplan,
                angular_step=angular_step,
            ).points
        return geometry.euler(radius, sign, p, with_arc_floorplan, npoints or None)

    segments = [
        (euler_points(+angle), 0.0, angle),
    ]
    if middle_length > 1e-6:
        segments.append((geometry.straight_points(middle_length), 0.0, 0.0))
    segments.append((euler_points(-angle), 0.0, -angle))
    points, _ = geometry.join(*segments)
    c = gf.Component("bend_s_offset")
    geometry.sweep(c, points, cross_section, 0, 0)
    c.info["length"] = round(geometry.path_length(points), 3)
    return c


def _quarter(angle: float) -> float:
    """`angle` snapped to the nearest quarter turn (gdsfactory9's
    `snap_angle`)."""
    return round(angle / 90.0) * 90.0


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
    bend_radius_error_type: str | None = None,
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
    cross_section = resolve_profile(cross_section, width=width, default="strip")
    points = geometry.bezier(control_points, npoints)
    if start_angle is None:
        start = math.degrees(
            math.atan2(
                control_points[1][1] - control_points[0][1],
                control_points[1][0] - control_points[0][0],
            )
        )
        if with_manhattan_facing_angles:
            start = _quarter(start)
    else:
        start = start_angle
    if end_angle is None:
        end = math.degrees(
            math.atan2(
                control_points[-1][1] - control_points[-2][1],
                control_points[-1][0] - control_points[-2][0],
            )
        )
        if with_manhattan_facing_angles:
            end = _quarter(end)
    else:
        end = end_angle
    import numpy as np

    from gdsfactory.functions import curvature
    from gdsfactory.snap import snap_to_grid

    if width_function is not None:
        # `geometry.sweep` sweeps a constant profile; a width that varies along
        # the path is `Path.extrude`'s job (gdsfactory's). gdsfactory samples
        # the width function by **arc length**, `Path.extrude` by point index,
        # so hand it a function that reads the arc-length fraction of the point
        # it is evaluated on.
        path_points = np.asarray(points, dtype=np.float64)
        lengths = np.concatenate(
            ([0.0], np.cumsum(np.linalg.norm(np.diff(path_points, axis=0), axis=1)))
        )
        t_arc = lengths / lengths[-1] if lengths[-1] else lengths
        last = len(t_arc) - 1

        def _by_arc_length(func: Callable[[float], float]) -> Callable[[float], float]:
            def wrapped(t: float) -> float:
                return func(float(t_arc[min(last, max(0, round(t * last)))]))

            return wrapped

        if callable(width_function):
            width_function = _by_arc_length(width_function)
        else:
            width_function = {
                band: _by_arc_length(func) for band, func in width_function.items()
            }
        c = gf.path.extrude(
            gf.path.Path(points, start_angle=start, end_angle=end),
            cross_section,
            width_function=width_function,
        )
        c.factory_name = "bezier"
    else:
        c = gf.Component("bezier")
        geometry.sweep(c, points, cross_section, start, end)
    c.info["length"] = round(geometry.path_length(points), 3)
    # gdsfactory carries the Bezier's minimum bend radius (snapped to grid); the
    # error type only decides how a radius below the profile's is reported.
    t = np.linspace(0, 1, len(points))
    curv = curvature(points, t)
    peak = float(np.max(np.abs(curv))) if len(curv) else 0.0
    min_bend_radius = (
        float("inf") if peak == 0 else float(snap_to_grid(float(1 / peak)))
    )
    # `info` holds finite numbers only, and a straight has no bend to record.
    if peak:
        c.info["min_bend_radius"] = min_bend_radius
    if not allow_min_radius_violation:
        validate_radius(cross_section, min_bend_radius, bend_radius_error_type)
    return c
