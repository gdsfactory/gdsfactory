import gdsfactory as gf
import gdsfactory.component_functions as cf
import gdsfactory.typings as gt
from gdsfactory.component_functions.bends.bend_euler import (
    _bend_euler as _bend_euler_impl,
)

__all__ = ["bend_euler", "bend_euler180", "bend_euler_all_angle", "bend_euler_s"]


@gf.cell
def _bend_euler(
    radius: float | None = 10.0,
    angle: float = 90.0,
    p: float = 0.5,
    with_arc_floorplan: bool = True,
    npoints: int | None = 0,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
    angular_step: float | None = None,
    bands: bool = False,
) -> gf.Component:
    """`bend_euler` with its `bands` flag, as `coupler90` needs it.

    The public `bend_euler` drops the flag on purpose; `coupler90` surfaces a
    profile's non-core bands as `e1`/`e2`, so the bend it places must be a
    **named** cell like every other child.

    """
    return _bend_euler_impl(
        radius=radius,
        angle=angle,
        p=p,
        with_arc_floorplan=with_arc_floorplan,
        npoints=npoints,
        cross_section=cross_section,
        angular_step=angular_step,
        bands=bands,
    )


@gf.cell(symbol="bend")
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
    return cf.bend_euler(
        radius=radius,
        angle=angle,
        p=p,
        with_arc_floorplan=with_arc_floorplan,
        npoints=npoints,
        cross_section=cross_section,
        angular_step=angular_step,
        layer=layer,
        width=width,
        allow_min_radius_violation=allow_min_radius_violation,
    )


@gf.cell(symbol="sbend")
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
    return cf.bend_euler_s(
        radius=radius,
        p=p,
        with_arc_floorplan=with_arc_floorplan,
        npoints=npoints,
        cross_section=cross_section,
        layer=layer,
        width=width,
        port1=port1,
        port2=port2,
        angular_step=angular_step,
        allow_min_radius_violation=allow_min_radius_violation,
        bend_euler="bend_euler",
    )


@gf.cell(symbol="bend180")
def bend_euler180(
    radius: float = 10.0,
    angle: float = 180.0,
    p: float = 0.5,
    with_arc_floorplan: bool = True,
    npoints: int = 0,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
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
    return cf.bend_euler180(
        radius=radius,
        angle=angle,
        p=p,
        with_arc_floorplan=with_arc_floorplan,
        npoints=npoints,
        cross_section=cross_section,
        bend_euler="bend_euler",
    )


@gf.cell(symbol="bend")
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
    return cf.bend_euler_all_angle(
        radius=radius,
        angle=angle,
        p=p,
        with_arc_floorplan=with_arc_floorplan,
        npoints=npoints,
        cross_section=cross_section,
        layer=layer,
        width=width,
        angular_step=angular_step,
        allow_min_radius_violation=allow_min_radius_violation,
        bend_euler="bend_euler",
    )
