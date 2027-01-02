"""bends.bend_topic: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import gdsfactory as gf
import gdsfactory.typings as gt
from gdsfactory.component_functions import _geometry as geometry
from gdsfactory.component_functions.layers import get_layer
from gdsfactory.component_functions.tapers._helpers import core
from gdsfactory.cross_section.utils import validate_radius, with_width

__all__ = ["bend_topic", "bend_topic180", "bend_topic_all_angle", "bend_topic_s"]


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
    return _bend_topic(
        radius=radius,
        angle=angle,
        p=p,
        npoints=npoints,
        cross_section=cross_section,
        layer=layer,
        width=width,
        allow_min_radius_violation=allow_min_radius_violation,
    )


def _bend_topic(
    radius: float | None = 0.0,
    angle: float = 90.0,
    p: float = 0.1,
    npoints: int = 100,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
    layer: gt.LayerSpec = "",
    width: float | None = 0.0,
    allow_min_radius_violation: bool = False,
    component: gf.Component | None = None,
) -> gf.Component:
    """`bend_topic`, built into `component` (a `ComponentAllAngle` for the
    all-angle variant, issue #29) when one is given."""
    # A profile **spec** (a name, a dict or a factory) resolves here, as
    # everywhere else: the wrapper records what the caller
    # passed, and the body reads the profile. Without this a string spec reached
    # `core`/`validate_radius` and raised `AttributeError: 'str' object has no
    # attribute 'radius_min'` instead of the profile's `ValueError`.
    cross_section = gf.get_cross_section(cross_section)
    radius = radius or 10.0
    if width:
        cross_section = with_width(cross_section, width)
    if layer not in ("", None):
        # A `layer` override draws the core alone, as in the other bends.
        half_width = core(cross_section)[1] / 2
        cross_section = gf.CrossSection(
            cross_section.name,
            [(get_layer(layer), -half_width, half_width)],
            radius_min=cross_section.radius_min,
            domain=cross_section.domain,
        )
    points, min_radius = geometry.topic(radius, angle, p, npoints)
    if not allow_min_radius_violation:
        validate_radius(cross_section, min_radius)
    c = gf.Component("bend_topic") if component is None else component
    geometry.sweep(c, points, cross_section, 0, angle)
    c.info["min_bend_radius"] = round(min_radius, 3)
    c.info["radius"] = radius
    c.info["length"] = geometry.path_length(points)
    return c


def bend_topic180(
    radius: float = 0.0,
    p: float = 0.1,
    npoints: int = 100,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
    layer: gt.LayerSpec = "",
    width: float = 0.0,
    *,
    bend_topic: gt.ComponentSpecOrComponent,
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
    cross_section = gf.get_cross_section(cross_section)
    c = gf.Component("bend_topic180")
    bend = gf.get_cell(bend_topic)(
        radius=radius,
        angle=180.0,
        p=p,
        npoints=npoints,
        cross_section=cross_section,
        layer=layer,
        width=width,
    )
    c.add_ports((c << bend).ports)
    c.info["length"] = bend.info["length"]
    # gdsfactory flattens here, so the netlist records no instances.
    c.flatten()
    return c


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
    *,
    bend_topic: gt.ComponentSpecOrComponent,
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
    cross_section = gf.get_cross_section(cross_section)
    c = gf.Component("bend_topic_s")
    bend = gf.get_cell(bend_topic)(
        radius=radius,
        angle=90,
        p=p,
        npoints=npoints,
        layer=layer,
        width=width,
        cross_section=cross_section,
        allow_min_radius_violation=allow_min_radius_violation,
    )
    first = c << bend
    second = (c << bend).connect(port1, first[port2], mirror=True)
    c.add_port(port1, port=first[port1])
    c.add_port(port2, port=second[port2])
    c.info["length"] = 2 * bend.info["length"]
    return c


def bend_topic_all_angle(
    radius: float | None = 0.0,
    angle: float = 90.0,
    p: float = 0.1,
    npoints: int = 100,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
    layer: gt.LayerSpec = "",
    width: float | None = 0.0,
    allow_min_radius_violation: bool = False,
    *,
    bend_topic: gt.ComponentSpecOrComponent,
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
    c = _bend_topic(
        radius=radius,
        angle=angle,
        p=p,
        npoints=npoints,
        cross_section=cross_section,
        layer=layer,
        width=width,
        allow_min_radius_violation=allow_min_radius_violation,
        component=gf.ComponentAllAngle("bend_topic_all_angle"),
    )
    # gdsfactory's all-angle bends record no info.
    c.info.clear()
    return c
