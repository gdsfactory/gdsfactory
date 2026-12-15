"""bends.bend_circular: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import gdsfactory as gf

from gdsfactory.component_functions import _geometry as geometry
from gdsfactory.component_functions._profile import resolve_profile
from gdsfactory.component_functions.xsections import strip
from gdsfactory.cross_section.utils import validate_radius


def bend_circular(
    radius=10.0,
    angle=90.0,
    npoints=0,
    cross_section=None,
    layer=None,
    width=None,
    angular_step=None,
    allow_min_radius_violation=False,
    port_type=None,
):
    """Returns a radial arc.

    Args:
        radius: in um. Defaults to cross_section_radius.
        angle: angle of arc (degrees).
        npoints: number of points.
        cross_section: spec (CrossSection, string or dict).
        layer: layer to use. Defaults to cross_section.layer.
        width: width to use. Defaults to cross_section.width.
        angular_step: If provided, determines the angular step (in degrees) between points. Mutually exclusive with npoints.
        allow_min_radius_violation: if True allows radius to be smaller than cross_section radius.

    Notes:
        A circular bend of `radius` through `angle` degrees; `npoints` 0 means
        gdsfactory9's default sampling (one point per 20 nm of arc). `layer`/`width`
        are gdsfactory9's deprecated profile spelling.
    """
    return _bend_circular(
        radius=radius,
        angle=angle,
        npoints=npoints,
        cross_section=cross_section,
        layer=layer,
        width=width,
        angular_step=angular_step,
        allow_min_radius_violation=allow_min_radius_violation,
        port_type=port_type,
    )


def _bend_circular(
    radius=10.0,
    angle=90.0,
    npoints=0,
    cross_section=None,
    layer=None,
    width=None,
    angular_step=None,
    allow_min_radius_violation=False,
    port_type=None,
    component=None,
):
    """`bend_circular`, built into `component` (a `ComponentAllAngle` for the
    all-angle variant, issue #29) when one is given."""
    cross_section = resolve_profile(
        cross_section, layer=layer, width=width, default="strip"
    )
    if not allow_min_radius_violation:
        validate_radius(cross_section, radius)
    c = gf.Component("bend_circular") if component is None else component
    if angular_step is not None:
        points = gf.path.arc(
            radius=radius, angle=angle, angular_step=angular_step
        ).points
    else:
        points = geometry.arc(radius, angle, npoints or None)
    geometry.sweep(c, points, cross_section, 0, angle, port_type=port_type)
    c.info["length"] = geometry.path_length(points)
    return c


def bend_circular180(
    radius=10.0, angle=180.0, npoints=0, cross_section="strip", *, bend_circular
):
    """`bend_circular` turned half round.

    Args:
        radius: in um. Defaults to cross_section_radius.
        angle: angle of arc (degrees).
        npoints: number of points.
        cross_section: spec (CrossSection, string or dict).
    """
    cross_section = gf.get_cross_section(cross_section)
    c = gf.Component("bend_circular180")
    bend = gf.get_cell(bend_circular)(
        radius=radius, angle=angle, npoints=npoints, cross_section=cross_section
    )
    c.add_ports((c << bend).ports)
    c.copy_child_info(bend)
    # gdsfactory flattens here, so the netlist records no instances.
    c.flatten()
    return c


def bend_circular_all_angle(
    radius=10.0,
    angle=90.0,
    npoints=0,
    cross_section=None,
    layer=None,
    width=None,
    angular_step=None,
    allow_min_radius_violation=False,
    *,
    bend_circular,
):
    """Returns a radial arc.

    Args:
        radius: in um. Defaults to cross_section_radius.
        angle: angle of arc (degrees).
        npoints: number of points.
        cross_section: spec (CrossSection, string or dict).
        layer: layer to use. Defaults to cross_section.layer.
        width: width to use. Defaults to cross_section.width.
        angular_step: If provided, determines the angular step (in degrees) between points. Mutually exclusive with npoints.
        allow_min_radius_violation: if True allows radius to be smaller than cross_section radius.

    Notes:
        gdsfactory9's `bend_circular_all_angle`: the same circular bend, with an
        arbitrary angle, swept point by
        point (issue #29): its polygons and ports keep their exact coordinates, so a parent that
        places it off grid rounds them once.
    """
    c = _bend_circular(
        radius=radius,
        angle=angle,
        npoints=npoints,
        cross_section=cross_section,
        layer=layer,
        width=width,
        angular_step=angular_step,
        allow_min_radius_violation=allow_min_radius_violation,
        component=gf.ComponentAllAngle("bend_circular_all_angle"),
    )
    # gdsfactory's all-angle bends record no info.
    c.info.clear()
    return c
