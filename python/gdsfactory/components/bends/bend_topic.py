import gdsfactory as gf
import gdsfactory.component_functions as cf
import gdsfactory.typings as gt

__all__ = ["bend_topic", "bend_topic180", "bend_topic_all_angle", "bend_topic_s"]


@gf.cell(symbol="bend")
def bend_topic(
    radius: float | None = 0.0,
    angle: float = 90.0,
    p: float = 0.1,
    npoints: int = 100,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
    layer: gt.LayerSpec = "",
    width: float | None = 0.0,
    allow_min_radius_violation: bool = False,
) -> gf.Component:
    """Returns a regular degree Third Order Polynomial Interconnected Circular (TOPIC) bend component.

    The implementation follows the description in this publication <https://arxiv.org/html/2411.15025v1>.

    The bend consists of three parts:
    a. Initial transition from straight to bend, known as TOP segment.
    b. Circular part whose center and radius are calculated analytically.
    c. Mirroring of TOP segment with respect to the bisection of the angle.

    Args:
        radius: radius at the start and end of bend.
        angle: total angle of the curve in degrees.
        p: used to calculate the angle of the bend at the end of TOP / start of circular arc, as p*angle. It should be within [0, 0.5).
        npoints: Number of points used per 360 degrees.
        cross_section: specification (CrossSection, string, CrossSectionFactory dict).
        layer: layer to use. Defaults to cross_section.layer.
        width: width to use. Defaults to cross_section.width.
        allow_min_radius_violation: if True allows radius to be smaller than cross_section radius.

    Notes:
        A Third Order Polynomial Interconnected Circular (TOPIC) bend of
        `radius` through `angle` degrees: two TOP transitions joined by the
        circular arc whose centre the constraint `p` fixes.
    """
    return cf.bend_topic(
        radius=radius,
        angle=angle,
        p=p,
        npoints=npoints,
        cross_section=cross_section,
        layer=layer,
        width=width,
        allow_min_radius_violation=allow_min_radius_violation,
    )


@gf.cell(symbol="bend180")
def bend_topic180(
    radius: float = 0.0,
    p: float = 0.1,
    npoints: int = 100,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
    layer: gt.LayerSpec = "",
    width: float = 0.0,
) -> gf.Component:
    """`bend_topic` turned half round (gdsfactory9's `bend_topic180`).

    Args:
        radius: radius at the start and end of bend.
        p: used to calculate the angle of the bend at the end of TOP / start of circular arc, as p*angle. It should be within [0, 0.5).
        npoints: Number of points used per 360 degrees.
        cross_section: specification (CrossSection, string, CrossSectionFactory dict).
        layer: layer to use. Defaults to cross_section.layer.
        width: width to use. Defaults to cross_section.width.
    """
    return cf.bend_topic180(
        radius=radius,
        p=p,
        npoints=npoints,
        cross_section=cross_section,
        layer=layer,
        width=width,
        bend_topic="bend_topic",
    )


@gf.cell(symbol="sbend")
def bend_topic_s(
    radius: float | None = 0.0,
    p: float = 0.1,
    npoints: int = 100,
    layer: gt.LayerSpec = "",
    width: float | None = 0.0,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
    port1: str = "o1",
    port2: str = "o2",
    allow_min_radius_violation: bool = False,
) -> gf.Component:
    """Sbend made of 2 topic bends.

    Args:
        radius: radius at the start and end of bend.
        p: used to calculate the angle of the bend at the end of TOP / start of circular arc, as p*angle. It should be within [0, 0.5).
        npoints: Number of points used per 360 degrees.
        layer: layer to use. Defaults to cross_section.layer.
        width: width to use. Defaults to cross_section.width.
        cross_section: specification (CrossSection, string, CrossSectionFactory dict).
        port1: input port name.
        port2: output port name.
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
        An S-bend of two 90-degree `bend_topic`s, the second mirrored so it
        ends parallel to where it started.
    """
    return cf.bend_topic_s(
        radius=radius,
        p=p,
        npoints=npoints,
        layer=layer,
        width=width,
        cross_section=cross_section,
        port1=port1,
        port2=port2,
        allow_min_radius_violation=allow_min_radius_violation,
        bend_topic="bend_topic",
    )


@gf.cell(symbol="bend")
def bend_topic_all_angle(
    radius: float | None = 0.0,
    angle: float = 90.0,
    p: float = 0.1,
    npoints: int = 100,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
    layer: gt.LayerSpec = "",
    width: float | None = 0.0,
    allow_min_radius_violation: bool = False,
) -> gf.Component:
    """Returns a Third Order Polynomial Interconnected Circular (TOPIC) bend component of arbitrary angle.

    The implementation follows the description in this publication <https://arxiv.org/html/2411.15025v1>.

    The bend consists of three parts:
    a. Initial transition from straight to bend, known as TOP segment.
    b. Circular part whose center and radius are calculated analytically.
    c. Mirroring of TOP segment with respect to the bisection of the angle.

    Args:
        radius: radius at the start and end of bend.
        angle: total angle of the curve in degrees.
        p: used to calculate the angle of the bend at the end of TOP / start of circular arc, as p*angle. It should be within [0, 0.5).
        npoints: Number of points used per 360 degrees.
        cross_section: specification (CrossSection, string, CrossSectionFactory dict).
        layer: layer to use. Defaults to cross_section.layer.
        width: width to use. Defaults to cross_section.width.
        allow_min_radius_violation: if True allows radius to be smaller than cross_section radius.

    Notes:
        gdsfactory9's `bend_topic_all_angle`: `bend_topic` with an arbitrary
        angle, swept point by
        point (issue #29): its polygons and
        ports keep their exact coordinates, so a parent that places it off
        grid rounds them once.
    """
    return cf.bend_topic_all_angle(
        radius=radius,
        angle=angle,
        p=p,
        npoints=npoints,
        cross_section=cross_section,
        layer=layer,
        width=width,
        allow_min_radius_violation=allow_min_radius_violation,
        bend_topic="bend_topic",
    )
