import gdsfactory as gf
import gdsfactory.component_functions as cf
import gdsfactory.typings as gt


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
        gdsfactory's default sampling (one point per 20 nm of arc). `layer`/`width`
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
        radius: in um. Defaults to cross_section_radius.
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
        radius: in um. Defaults to cross_section_radius.
        angle: angle of arc (degrees).
        npoints: number of points.
        cross_section: spec (CrossSection, string or dict).
        layer: layer to use. Defaults to cross_section.layer.
        width: width to use. Defaults to cross_section.width.
        angular_step: If provided, determines the angular step (in degrees) between points. Mutually exclusive with npoints.
        allow_min_radius_violation: if True allows radius to be smaller than cross_section radius.

    Notes:
        gdsfactory's `bend_circular_all_angle`: the same circular bend, whose
        ports gdsfactory keeps off the grid. A stored gdsfactory10 cell is on the grid, so this is the demo's `bend_circular`; the angle may be
        arbitrary.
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
