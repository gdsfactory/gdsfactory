import gdsfactory as gf
import gdsfactory.component_functions as cf
import gdsfactory.typings as gt
from gdsfactory.component_functions.bends.bend_modified_hermite import (
    _hermite_bus as _hermite_bus_impl,
)

__all__ = [
    "bend_modified_hermite",
    "bend_modified_hermite180",
    "bend_modified_hermite_all_angle",
    "bend_modified_hermite_s",
]


@gf.cell(symbol="bend")
def _hermite_bus(
    inner: gt.ComponentSpecOrComponent,
    angle: float,
    gap: float,
    cross_section: gf.cross_section.CrossSectionSpec,
) -> gf.Component:
    """The bus following the outer wall of a 90 degree modified Hermite bend."""
    return _hermite_bus_impl(
        inner=inner, angle=angle, gap=gap, cross_section=cross_section
    )


@gf.cell(symbol="bend-south-west")
def bend_modified_hermite(
    radius: float = 15.0,
    angle: float = 90.0,
    inner_tangent_magnitude: float | None = None,
    outer_tangent_magnitude: float | None = None,
    npoints: int = 100,
    width1: float | None = None,
    width2: float | None = None,
    cross_section: gf.cross_section.CrossSectionSpec | None = None,
    layer: gt.LayerSpec | None = None,
    port1: str = "o1",
    port2: str = "o2",
    allow_min_radius_violation: bool = False,
    width: float | None = None,
) -> gf.Component:
    """Modified Hermite curve, described in "Low-Loss Silicon Nitride Bent Waveguides at O-Band with Modified Hermite Curves", Donghao Li et al, <https://www.mdpi.com/2304-6732/13/2/175> .

    The 15 um, 90 degree reference design uses Table 3 of the paper.

    The automatic tangents give a geometric starting point. Pass explicit
    magnitudes for a design optimized for a particular waveguide.

    Args:
        radius: effective bend radius
        angle: angle, in degrees.
        inner_tangent_magnitude: inner-wall tangent length, automatic if omitted.
        outer_tangent_magnitude: outer-wall tangent length, automatic if omitted.
        npoints: number of points to use for the inner wall of the curve, and the outer wall.
        width: common port width. Defaults to cross_section.width.
        width1: input width. Overrides width.
        width2: output width. Overrides width.
        cross_section: spec (CrossSection, string or dict).
        layer: layer to use. Defaults to cross_section.layer.
        port1: name of input port.
        port2: name of output port.
        allow_min_radius_violation: if True allows radius to be smaller than cross_section radius.

    Notes:
        The 90 degree defaults scale with radius. A half turn sets
        each wall's midpoint at its mean radius. Fully automatic bends
        above 180 degrees use two equal turns with a shared tangent.
        A bend whose inner and outer edges are separate Hermite curves, from
        `width1` at `(radius, 0)` heading north to `width2` at `angle`
        (`width1`/`width2` fall back to `width`, and an explicit `0.0`
        is a zero width). `o1` faces south.
    """
    return cf.bend_modified_hermite(
        radius=radius,
        angle=angle,
        inner_tangent_magnitude=inner_tangent_magnitude,
        outer_tangent_magnitude=outer_tangent_magnitude,
        npoints=npoints,
        width1=width1,
        width2=width2,
        width=width,
        cross_section=cross_section,
        layer=layer,
        port1=port1,
        port2=port2,
        allow_min_radius_violation=allow_min_radius_violation,
    )


@gf.cell(symbol="sbend-vertical")
def bend_modified_hermite_s(
    radius: float = 15.0,
    inner_tangent_magnitude: float = 26.5,
    outer_tangent_magnitude: float = 30.0,
    npoints: int = 100,
    cross_section: gf.cross_section.CrossSectionSpec | None = None,
    layer: gt.LayerSpec | None = None,
    width: float | None = None,
    port1: str = "o1",
    port2: str = "o2",
    allow_min_radius_violation: bool = False,
) -> gf.Component:
    """Sbend made of 2 modified Hermite bends.

    Args:
        radius: effective bend radius
        inner_tangent_magnitude: a1 parameter from Li et al.
        outer_tangent_magnitude: a2 parameter from Li et al.
        npoints: number of points to use for the inner wall of the curve, and the outer wall.
        cross_section: spec (CrossSection, string or dict).
        layer: layer to use. Defaults to cross_section.layer.
        width: width  at input and output (the width generally varies in the interior of the bend). Defaults to cross_section.width.
        port1: name of input port.
        port2: name of output port.
        allow_min_radius_violation: if True allows radius to be smaller than cross_section radius.

    Notes:
        An S-bend of two 90-degree modified-Hermite bends, the second mirrored
        so it ends parallel to where it started.
    """
    return cf.bend_modified_hermite_s(
        radius=radius,
        inner_tangent_magnitude=inner_tangent_magnitude,
        outer_tangent_magnitude=outer_tangent_magnitude,
        npoints=npoints,
        cross_section=cross_section,
        layer=layer,
        width=width,
        port1=port1,
        port2=port2,
        allow_min_radius_violation=allow_min_radius_violation,
        bend_modified_hermite="bend_modified_hermite",
    )


@gf.cell(symbol="bend180-south")
def bend_modified_hermite180(
    radius: float = 15.0,
    angle: float = 180.0,
    inner_tangent_magnitude: float = 26.5,
    outer_tangent_magnitude: float = 30.0,
    npoints: int = 100,
    width1: float | None = None,
    width2: float | None = None,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
) -> gf.Component:
    """`bend_modified_hermite` through 180 degrees.

    Args:
        radius: effective bend radius
        angle: angle, in degrees.
        inner_tangent_magnitude: a1 parameter from Li et al.
        outer_tangent_magnitude: a2 parameter from Li et al.
        npoints: number of points to use for the inner wall of the curve, and the outer wall.
        width1: width to use at input. Defaults to cross_section.width.
        width2: width to use at output. Defaults to cross_section.width.
        cross_section: spec (CrossSection, string or dict).
    """
    return cf.bend_modified_hermite180(
        radius=radius,
        angle=angle,
        inner_tangent_magnitude=inner_tangent_magnitude,
        outer_tangent_magnitude=outer_tangent_magnitude,
        npoints=npoints,
        width1=width1,
        width2=width2,
        cross_section=cross_section,
        bend_modified_hermite="bend_modified_hermite",
    )


@gf.cell(symbol="bend-south-west")
def bend_modified_hermite_all_angle(
    radius: float = 15.0,
    angle: float = 90.0,
    inner_tangent_magnitude: float | None = None,
    outer_tangent_magnitude: float | None = None,
    npoints: int = 100,
    width1: float | None = None,
    width2: float | None = None,
    cross_section: gf.cross_section.CrossSectionSpec | None = None,
    layer: gt.LayerSpec | None = None,
    port1: str = "o1",
    port2: str = "o2",
    allow_min_radius_violation: bool = False,
    width: float | None = None,
) -> gf.Component:
    """Modified Hermite curve, described in "Low-Loss Silicon Nitride Bent Waveguides at O-Band with Modified Hermite Curves", Donghao Li et al, <https://www.mdpi.com/2304-6732/13/2/175> .

    The 15 um, 90 degree reference design uses Table 3 of the paper.

    This is the all_angle version that can handle angles that aren't integer multiples of 90 degrees.


    The automatic tangents give a geometric starting point. Pass explicit
    magnitudes for a design optimized for a particular waveguide.

    Args:
        radius: effective bend radius
        angle: angle, in degrees.
        inner_tangent_magnitude: inner-wall tangent length, automatic if omitted.
        outer_tangent_magnitude: outer-wall tangent length, automatic if omitted.
        npoints: number of points to use for the inner wall of the curve, and the outer wall.
        width: common port width. Defaults to cross_section.width.
        width1: input width. Overrides width.
        width2: output width. Overrides width.
        cross_section: spec (CrossSection, string or dict).
        layer: layer to use. Defaults to cross_section.layer.
        port1: name of input port.
        port2: name of output port.
        allow_min_radius_violation: if True allows radius to be smaller than cross_section radius.

    Notes:
        The 90 degree defaults scale with radius. A half turn sets
        each wall's midpoint at its mean radius. Fully automatic bends
        above 180 degrees use two equal turns with a shared tangent.
        gdsfactory9's `bend_modified_hermite_all_angle`: `bend_modified_hermite`
        with an arbitrary angle, swept point by
        point (issue #29): its polygons and
        ports keep their exact coordinates, so a parent that places it off
        grid rounds them once.
    """
    return cf.bend_modified_hermite_all_angle(
        radius=radius,
        angle=angle,
        inner_tangent_magnitude=inner_tangent_magnitude,
        outer_tangent_magnitude=outer_tangent_magnitude,
        npoints=npoints,
        width1=width1,
        width2=width2,
        width=width,
        cross_section=cross_section,
        layer=layer,
        port1=port1,
        port2=port2,
        allow_min_radius_violation=allow_min_radius_violation,
        bend_modified_hermite="bend_modified_hermite",
    )
