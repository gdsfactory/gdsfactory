import gdsfactory as gf
import gdsfactory.component_functions as cf
import gdsfactory.typings as gt

__all__ = ["bend_circular", "bend_circular180", "bend_circular_all_angle"]


@gf.cell(symbol="bend")
def bend_circular(
    radius: float | None = 10.0,
    angle: float = 90.0,
    npoints: int | None = 0,
    cross_section: gf.cross_section.CrossSectionSpec | None = None,
    layer: gt.LayerSpec | None = None,
    width: float | None = None,
    angular_step: float | None = None,
    allow_min_radius_violation: bool = False,
    port_type: str | None = None,
) -> gf.Component:
    """Returns a radial arc.

    Args:
        radius: bend radius in um. Defaults to 10; None is not a radius.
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
    return cf.bend_circular(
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


@gf.cell(symbol="bend180")
def bend_circular180(
    radius: float = 10.0,
    angle: float = 180.0,
    npoints: int = 0,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
) -> gf.Component:
    """`bend_circular` turned half round.

    Args:
        radius: bend radius in um. Defaults to 10; None is not a radius.
        angle: angle of arc (degrees).
        npoints: number of points.
        cross_section: spec (CrossSection, string or dict).
    """
    return cf.bend_circular180(
        radius=radius,
        angle=angle,
        npoints=npoints,
        cross_section=cross_section,
        bend_circular="bend_circular",
    )


@gf.cell(symbol="bend")
def bend_circular_all_angle(
    radius: float | None = 10.0,
    angle: float = 90.0,
    npoints: int | None = 0,
    cross_section: gf.cross_section.CrossSectionSpec | None = None,
    layer: gt.LayerSpec | None = None,
    width: float | None = None,
    angular_step: float | None = None,
    allow_min_radius_violation: bool = False,
) -> gf.Component:
    """Returns a radial arc.

    Args:
        radius: bend radius in um. Defaults to 10; None is not a radius.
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
    return cf.bend_circular_all_angle(
        radius=radius,
        angle=angle,
        npoints=npoints,
        cross_section=cross_section,
        layer=layer,
        width=width,
        angular_step=angular_step,
        allow_min_radius_violation=allow_min_radius_violation,
        bend_circular="bend_circular",
    )
