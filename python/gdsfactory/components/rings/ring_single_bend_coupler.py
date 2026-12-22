import gdsfactory as gf
import gdsfactory.component_functions as cf
import gdsfactory.typings as gt
from gdsfactory.component_functions.rings.ring_single_bend_coupler import (
    _coupler_bend_outer as _coupler_bend_outer_impl,
)

__all__ = ["coupler_bend", "coupler_ring_bend", "ring_single_bend_coupler"]


@gf.cell(symbol="bend")
def _coupler_bend_outer(
    bend: gt.ComponentSpecOrComponent,
    radius: float,
    angle: float,
    gap: float,
    cross_section_inner: gf.cross_section.CrossSectionSpec,
    cross_section_outer: gf.cross_section.CrossSectionSpec,
) -> gf.Component:
    """The bus beside a quarter turn, ending at the escape tangent."""
    return _coupler_bend_outer_impl(
        bend=bend,
        radius=radius,
        angle=angle,
        gap=gap,
        cross_section_inner=cross_section_inner,
        cross_section_outer=cross_section_outer,
    )


@gf.cell(symbol="coupler-bend")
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
        their ends. The bends are placed off-grid. With the built-in
        all-angle Euler and TOPIC bends, the bus follows a normal offset
        of the inner bend up to half the coverage angle. This requires
        a positive gap, coverage up to 180 degrees and centred cores.
    """
    return cf.coupler_bend(
        radius=radius,
        coupler_gap=coupler_gap,
        coupling_angle_coverage=coupling_angle_coverage,
        cross_section_inner=cross_section_inner,
        cross_section_outer=cross_section_outer,
        bend=bend,
        bend_output=bend_output,
        _coupler_bend_outer=_coupler_bend_outer,
    )


@gf.cell(symbol="coupler-ring-bend")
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
    return cf.coupler_ring_bend(
        radius=radius,
        coupler_gap=coupler_gap,
        coupling_angle_coverage=coupling_angle_coverage,
        length_x=length_x,
        cross_section_inner=cross_section_inner,
        cross_section_outer=cross_section_outer,
        bend=bend,
        bend_output=bend_output,
        straight=straight,
        coupler_bend="coupler_bend",
    )


@gf.cell(symbol="ring-single")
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
    return cf.ring_single_bend_coupler(
        radius=radius,
        gap=gap,
        coupling_angle_coverage=coupling_angle_coverage,
        bend_all_angle=bend_all_angle,
        bend=bend,
        bend_output=bend_output,
        length_x=length_x,
        length_y=length_y,
        cross_section_inner=cross_section_inner,
        cross_section_outer=cross_section_outer,
        coupler_ring_bend="coupler_ring_bend",
        straight="straight",
    )
