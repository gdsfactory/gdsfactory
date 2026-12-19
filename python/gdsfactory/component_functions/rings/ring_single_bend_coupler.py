"""rings.ring_single_bend_coupler: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import math

import gdsfactory as gf
import gdsfactory.typings as gt
from gdsfactory.component_functions import _geometry as geometry
from gdsfactory.component_functions.bends.bend_modified_hermite import _is_hermite
from gdsfactory.component_functions.couplers.coupler90 import _align_input
from gdsfactory.component_functions.tapers._helpers import core

__all__ = ["coupler_bend", "coupler_ring_bend", "ring_single_bend_coupler"]


def coupler_bend(
    radius: float | None = 0.0,
    coupler_gap: float = 0.2,
    coupling_angle_coverage: float = 120.0,
    cross_section_inner: gf.cross_section.CrossSectionSpec = "strip",
    cross_section_outer: gf.cross_section.CrossSectionSpec = "strip",
    bend: gt.ComponentSpecOrComponent = "bend_circular_all_angle",
    bend_output: gt.ComponentSpecOrComponent = "bend_euler",
) -> gf.Component:
    """Compact curved coupler with bezier escape.

    TODO: fix for euler bends.

    Args:
        radius: um.
        coupler_gap: um.
        coupling_angle_coverage: degrees.
        cross_section_inner: spec inner bend.
        cross_section_outer: spec outer bend.
        bend: for bend.
        bend_output: for bend.

    ```text
            r   4
            |   |
            |  / ___3
            | / /
        2____/ /
        1_____/
    ```

    Notes:
        A compact curved coupler: an inner 90-degree bend and a shallower outer
        one over a `coupling_angle_coverage` arc, the outer escaping through a
        `bend_output` bend. Ports `o1`/`o2` at the outer/inner starts, `o3`/`o4` at
        their ends. The bends are placed off-grid. A modified Hermite
        bend couples along its outer wall. The escape bend's input can
        have a translated origin or a different heading.
    """
    cross_section_inner = gf.get_cross_section(cross_section_inner)
    cross_section_outer = gf.get_cross_section(cross_section_outer)
    c = gf.Component("coupler_bend")
    xi, xo = cross_section_inner, cross_section_outer
    angle_inner = 90.0
    angle_outer = coupling_angle_coverage / 2
    radius = radius or 10.0

    bend_inner_right = gf.get_component(
        bend, radius=radius, cross_section=xi, angle=angle_inner
    )
    spacing = coupler_gap + core(xo)[1] / 2 + bend_inner_right["o1"].width / 2
    hermite = _is_hermite(bend_inner_right)
    if hermite:
        bend_output_right = gf.get_cell("_hermite_bus")(
            inner=bend_inner_right, angle=angle_outer, gap=coupler_gap, cross_section=xo
        )
    else:
        bend_output_right = gf.get_component(
            bend, radius=radius + spacing, cross_section=xo, angle=angle_outer
        )
    bend_inner_ref = c.add_ref(bend_inner_right)
    _align_input(bend_inner_ref)
    bend_output_ref = c.add_ref(bend_output_right)

    output = gf.get_component(bend_output, angle=angle_outer, cross_section=xo)
    # Place the output bend off-grid at the outer bend's true (unrounded)
    # endpoint, so the joint keeps its double-precision position;
    # `connect` would use the stored bend's rounded port.
    origin = (
        bend_output_ref["o2"].center
        if hermite
        else geometry.arc(radius + spacing, angle_outer)[-1]
    )
    # The escape is reflected before rotation. Align its actual input
    # port, which need not be at (0, 0) or point west.
    entrance = output["o1"]
    rotation = angle_outer + (entrance.angle - 180)
    radians = math.radians(rotation)
    dx = entrance.x * math.cos(radians) + entrance.y * math.sin(radians)
    dy = entrance.x * math.sin(radians) - entrance.y * math.cos(radians)
    output_ref = c.add_ref_off_grid(
        output, origin[0] - dx, origin[1] - dy, angle=rotation, reflection=True
    )
    # gdsfactory `connect`s the output bend, which records the net; record it
    # here without moving the off-grid reference.
    c.record_route_connect(output_ref["o1"], bend_output_ref["o2"])

    bend_inner_ref.movey(spacing)

    c.add_port("o1", port=bend_output_ref["o1"])
    c.add_port("o2", port=bend_inner_ref["o1"])
    c.add_port("o3", port=output_ref["o2"])
    c.add_port("o4", port=bend_inner_ref["o2"])
    return c


def coupler_ring_bend(
    radius: float | None = 0.0,
    coupler_gap: float = 0.2,
    coupling_angle_coverage: float = 90.0,
    length_x: float = 0.0,
    cross_section_inner: gf.cross_section.CrossSectionSpec = "strip",
    cross_section_outer: gf.cross_section.CrossSectionSpec = "strip",
    bend: gt.ComponentSpecOrComponent = "bend_circular_all_angle",
    bend_output: gt.ComponentSpecOrComponent = "bend_euler",
    straight: gt.ComponentSpecOrComponent = "straight",
    *,
    coupler_bend: gt.ComponentSpecOrComponent,
) -> gf.Component:
    """Two back-to-back coupler_bend.

    Args:
        radius: um. Default is None, which uses the default radius of the cross_section.
        coupler_gap: um.
        coupling_angle_coverage: degrees.
        length_x: horizontal straight length.
        cross_section_inner: spec inner bend.
        cross_section_outer: spec outer bend.
        bend: for bend.
        bend_output: for bend.
        straight: for straight.

    Notes:
        Two `coupler_bend`s back to back, joined by inner and outer straights
        of `length_x`. Ports `o1`/`o2` at the left, `o4`/`o3` at the right.
    """
    cross_section_inner = gf.get_cross_section(cross_section_inner)
    cross_section_outer = gf.get_cross_section(cross_section_outer)
    c = gf.Component("coupler_ring_bend")
    cp = gf.get_cell(coupler_bend)(
        radius=radius,
        coupler_gap=coupler_gap,
        coupling_angle_coverage=coupling_angle_coverage,
        cross_section_inner=cross_section_inner,
        cross_section_outer=cross_section_outer,
        bend=bend,
        bend_output=bend_output,
    )
    inner = gf.get_component(
        straight, length=length_x, cross_section=cross_section_inner
    )
    outer = gf.get_component(
        straight, length=length_x, cross_section=cross_section_outer
    )

    coupler_right = c << cp
    coupler_left = c << cp
    straight_inner = (c << inner).movex(-length_x / 2)
    straight_outer = (c << outer).movex(-length_x / 2)

    coupler_left.connect("o1", straight_outer["o1"])
    straight_inner.connect("o1", coupler_left["o2"])
    coupler_right.connect("o2", straight_inner["o2"], mirror=True)
    straight_outer.connect("o2", coupler_right["o1"])

    c.add_port("o1", port=coupler_left["o3"])
    c.add_port("o2", port=coupler_left["o4"])
    c.add_port("o4", port=coupler_right["o3"])
    c.add_port("o3", port=coupler_right["o4"])
    return c


def ring_single_bend_coupler(
    radius: float = 5.0,
    gap: float = 0.2,
    coupling_angle_coverage: float = 180.0,
    bend_all_angle: str = "bend_circular_all_angle",
    bend: gt.ComponentSpecOrComponent = "bend_circular",
    bend_output: gt.ComponentSpecOrComponent = "bend_euler",
    length_x: float = 0.6,
    length_y: float = 0.6,
    cross_section_inner: gf.cross_section.CrossSectionSpec = "strip",
    cross_section_outer: gf.cross_section.CrossSectionSpec = "strip",
    *,
    coupler_ring_bend: gt.ComponentSpecOrComponent,
    straight: gt.ComponentSpecOrComponent,
) -> gf.Component:
    """Returns ring with curved coupler.

    TODO: enable euler bends.

    Args:
        radius: um.
        gap: um.
        coupling_angle_coverage: degrees.
        bend_all_angle: for bend.
        bend: for bend.
        bend_output: for bend.
        length_x: horizontal straight length.
        length_y: vertical straight length.
        cross_section_inner: spec inner bend.
        cross_section_outer: spec outer bend.

    Notes:
        A ring with a curved coupler: a `coupler_ring_bend` closed by straights
        and bends. Ports `o1` and `o2` on the bus (the coupler's outer ports).
    """
    cross_section_inner = gf.get_cross_section(cross_section_inner)
    cross_section_outer = gf.get_cross_section(cross_section_outer)
    c = gf.Component("ring_single_bend_coupler")
    coupler = gf.get_cell(coupler_ring_bend)(
        radius=radius,
        coupler_gap=gap,
        coupling_angle_coverage=coupling_angle_coverage,
        length_x=length_x,
        cross_section_inner=cross_section_inner,
        cross_section_outer=cross_section_outer,
        bend=bend_all_angle,
        bend_output=bend_output,
    )
    cb = c << coupler
    cross_section = cross_section_inner
    sx = gf.get_cell(straight)(length=length_x, cross_section=cross_section)
    sy = gf.get_cell(straight)(length=length_y, cross_section=cross_section)
    b = gf.get_component(bend, cross_section=cross_section, radius=radius)
    sl = c << sy
    sr = c << sy
    bl = c << b
    br = c << b
    st = c << sx

    sl.connect("o1", cb["o2"])
    bl.connect("o2", sl["o2"], mirror=True)
    st.connect("o2", bl["o1"])
    sr.connect("o1", br["o1"])
    sr.connect("o2", cb["o3"])
    br.connect("o2", st["o1"], mirror=True)

    c.add_port("o2", port=cb["o4"])
    c.add_port("o1", port=cb["o1"])
    c.flatten()
    return c
