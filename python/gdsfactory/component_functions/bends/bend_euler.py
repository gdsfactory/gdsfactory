"""bends.bend_euler: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import numpy as np

import gdsfactory as gf
import gdsfactory.typings as gt
from gdsfactory.component_functions import _geometry as geometry
from gdsfactory.component_functions._profile import resolve_profile
from gdsfactory.cross_section.utils import validate_radius

__all__ = ["bend_euler", "bend_euler180", "bend_euler_all_angle", "bend_euler_s"]


def _bend_euler(
    radius: float | None = 10.0,
    angle: float = 90.0,
    p: float = 0.5,
    with_arc_floorplan: bool = True,
    npoints: int | None = 0,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
    angular_step: float | None = None,
    bands: bool = False,
    component: gf.Component | None = None,
) -> gf.Component:
    """An Euler bend through `angle` degrees: a fraction `p` of the turn has
    linearly varying curvature, the rest is circular. With `with_arc_floorplan`
    it ends where a circular bend of `radius` would; otherwise `radius` is its
    minimum radius of curvature. `angular_step` (degrees per point) is
    gdsfactory9's sampling control."""
    # A profile **spec** (a name, a dict or a factory) resolves here, as
    # everywhere else: the wrapper records what the caller
    # passed, and the body reads the profile. Without this a string spec reached
    # `cross_section.bands()` and raised (the internal deferred-decisions log entry 22).
    cross_section = gf.get_cross_section(cross_section)
    radius = geometry.require_bend_radius(radius)
    c = gf.Component("bend_euler") if component is None else component
    if angular_step is not None:
        points = gf.path.euler(
            radius=radius,
            angle=angle,
            p=p,
            use_eff=with_arc_floorplan,
            angular_step=angular_step,
        ).points
    else:
        points = geometry.euler(radius, angle, p, with_arc_floorplan, npoints or None)
    points = np.asarray(points, dtype=float)
    # A band beyond the profile's core group surfaces as `e1`/`e2`, … when
    # `bands` is set (gdsfactory's bend cells carry them; a ring heater reads
    # the heater band).
    extra = None
    if bands:
        non_core = [
            index
            for index in range(len(cross_section.bands()))
            if index not in cross_section.core_bands
        ]
        extra = {
            index: (f"e{2 * j + 1}", f"e{2 * j + 2}")
            for j, index in enumerate(non_core)
        }
    geometry.sweep(c, points, cross_section, 0, angle, extra_ports=extra)
    c.info["length"] = geometry.path_length(points)
    c.info["radius"] = float(radius)
    return c


def bend_euler_s(
    radius: float | None = 10.0,
    p: float = 0.5,
    with_arc_floorplan: bool = True,
    npoints: int | None = 0,
    cross_section: gf.cross_section.CrossSectionSpec | None = None,
    layer: gt.LayerSpec | None = None,
    width: float | None = None,
    port1: str = "o1",
    port2: str = "o2",
    angular_step: float | None = None,
    allow_min_radius_violation: bool = False,
    *,
    bend_euler: gt.ComponentSpecOrComponent,
) -> gf.Component:
    """Sbend made of 2 euler bends.

    Args:
        radius: bend radius in um. Defaults to 10; None is not a radius.
        p: Proportion of the curve that is an Euler curve.
        with_arc_floorplan: If False: `radius` is the minimum radius of curvature.
        npoints: Number of points used per 360 degrees.
        cross_section: specification (CrossSection, string, CrossSectionFactory dict).
        layer: layer to use. Defaults to cross_section.layer.
        width: width to use. Defaults to cross_section.width.
        port1: input port name.
        port2: output port name.
        angular_step: if not None, the angle step in degrees for the all_angle bend.
        allow_min_radius_violation: if True allows radius to be smaller than cross_section radius.

    ```text
                        _____ o2
                       /
                      /
                     /
                    /
                    |
                   /
                  /
                 /
         o1_____/
    ```

    Notes:
        An S-bend of two 90-degree Euler bends, the second mirrored so the path
        turns left, then right, ending parallel to where it started.
    """
    cross_section = resolve_profile(
        cross_section, layer=layer, width=width, default="strip"
    )
    radius = geometry.require_bend_radius(radius)
    c = gf.Component("bend_euler_s")
    bend = gf.get_cell(bend_euler)(
        radius=radius,
        angle=90.0,
        p=p,
        with_arc_floorplan=with_arc_floorplan,
        npoints=npoints,
        cross_section=cross_section,
        angular_step=angular_step,
        allow_min_radius_violation=allow_min_radius_violation,
    )
    first = c << bend
    # The second bend, connected mirrored, turns back the other way.
    second = (c << bend).connect("o1", first["o2"], mirror=True)
    c.add_port(port1, port=first["o1"])
    c.add_port(port2, port=second["o2"])
    return c


def bend_euler180(
    radius: float = 10.0,
    angle: float = 180.0,
    p: float = 0.5,
    with_arc_floorplan: bool = True,
    npoints: int = 0,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
    *,
    bend_euler: gt.ComponentSpecOrComponent,
) -> gf.Component:
    """`bend_euler` turned half round.

    Args:
        radius: bend radius in um. Defaults to 10; None is not a radius.
        angle: total angle of the curve.
        p: Proportion of the curve that is an Euler curve.
        with_arc_floorplan: if True the size of the bend will be adjusted to match an arc bend with the specified radius. If False: `radius` is the minimum radius of curvature.
        npoints: Number of points used per 360 degrees.
        cross_section: specification (CrossSection, string, CrossSectionFactory dict).
    """
    cross_section = gf.get_cross_section(cross_section)
    c = gf.Component("bend_euler180")
    bend = gf.get_cell(bend_euler)(
        radius=radius,
        angle=angle,
        p=p,
        with_arc_floorplan=with_arc_floorplan,
        npoints=npoints,
        cross_section=cross_section,
    )
    c.add_ports((c << bend).ports)
    c.copy_child_info(bend)
    # gdsfactory flattens here, so the netlist records no instances.
    c.flatten()
    return c


def bend_euler_all_angle(
    radius: float | None = 10.0,
    angle: float = 90.0,
    p: float = 0.5,
    with_arc_floorplan: bool = True,
    npoints: int | None = 0,
    cross_section: gf.cross_section.CrossSectionSpec | None = None,
    layer: gt.LayerSpec | None = None,
    width: float | None = None,
    angular_step: float | None = None,
    allow_min_radius_violation: bool = False,
    *,
    bend_euler: gt.ComponentSpecOrComponent,
) -> gf.Component:
    """Regular degree euler bend.

    Args:
        radius: bend radius in um. Defaults to 10; None is not a radius.
        angle: total angle of the curve.
        p: Proportion of the curve that is an Euler curve.
        with_arc_floorplan: If False: `radius` is the minimum radius of curvature
        npoints: Number of points used per 360 degrees.
        cross_section: specification (CrossSection, string, CrossSectionFactory dict).
        layer: layer to use. Defaults to cross_section.layer.
        width: width to use. Defaults to cross_section.width.
        angular_step: if not None, the angle step in degrees for the all_angle bend.
        allow_min_radius_violation: if True allows radius to be smaller than cross_section radius.

    Notes:
        gdsfactory9's `bend_euler_all_angle`: `bend_euler`'s geometry, with an
        arbitrary angle, swept point by
        point (issue #29): its polygons and ports keep their exact coordinates, so a parent that
        places it off grid rounds them once.
    """
    cross_section = resolve_profile(
        cross_section, layer=layer, width=width, default="strip"
    )
    radius = geometry.require_bend_radius(radius)
    if not allow_min_radius_violation:
        validate_radius(cross_section, radius)
    c = _bend_euler(
        radius,
        angle,
        p,
        with_arc_floorplan,
        npoints,
        cross_section,
        angular_step,
        component=gf.ComponentAllAngle("bend_euler_all_angle"),
    )
    # gdsfactory's all-angle bends record no info.
    c.info.clear()
    return c


def bend_euler(
    radius: float | None = 10.0,
    angle: float = 90.0,
    p: float = 0.5,
    with_arc_floorplan: bool = True,
    npoints: int | None = 0,
    cross_section: gf.cross_section.CrossSectionSpec | None = None,
    angular_step: float | None = None,
    layer: gt.LayerSpec | None = None,
    width: float | None = None,
    allow_min_radius_violation: bool = False,
) -> gf.Component:
    """Regular degree euler bend.

    Args:
        radius: bend radius in um. Defaults to 10; None is not a radius.
        angle: total angle of the curve.
        p: Proportion of the curve that is an Euler curve.
        with_arc_floorplan: if True the size of the bend will be adjusted to match an arc bend with the specified radius. If False: `radius` is the minimum radius of curvature.
        npoints: Number of points used per 360 degrees.
        cross_section: specification (CrossSection, string, CrossSectionFactory dict).
        angular_step: if not None, the angle step in degrees for the all_angle bend.
        layer: layer to use. Defaults to cross_section.layer.
        width: width to use. Defaults to cross_section.width.
        allow_min_radius_violation: if True allows radius to be smaller than cross_section radius.

    Notes:
        `_bend_euler` without its private `bands` flag.
        The flag surfaces a profile's non-core bands as ports and only `coupler90`
        needs it, so it lives on the helper. `layer`/`width` are gdsfactory9's
        deprecated profile spelling.
    """
    cross_section = resolve_profile(
        cross_section, layer=layer, width=width, default="strip"
    )
    radius = geometry.require_bend_radius(radius)
    if not allow_min_radius_violation:
        validate_radius(cross_section, radius)
    return _bend_euler(
        radius, angle, p, with_arc_floorplan, npoints, cross_section, angular_step
    )
