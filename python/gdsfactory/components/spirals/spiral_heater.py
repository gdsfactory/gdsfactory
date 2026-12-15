from collections.abc import Sequence

import gdsfactory as gf
import gdsfactory.component_functions as cf
import gdsfactory.typings as gt

__all__ = [
    "spiral_racetrack",
    "spiral_racetrack_fixed_length",
    "spiral_racetrack_heater_doped",
    "spiral_racetrack_heater_metal",
]


@gf.cell
def spiral_racetrack(
    straight_length: float = 20.0,
    min_radius: float | None = 10.0,
    spacings: Sequence[float] = (2, 2, 3, 3, 2, 2),
    straight: gt.ComponentSpecOrComponent = "straight",
    bend: gt.ComponentSpecOrComponent = "bend_euler",
    bend_s: gt.ComponentSpecOrComponent = "bend_s",
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
    cross_section_s: gf.cross_section.CrossSectionSpec | None = None,
    extra_90_deg_bend: bool = False,
    allow_min_radius_violation: bool = False,
) -> gf.Component:
    """Returns Racetrack-Spiral.

    Args:
        straight_length: length of the straight segments in um.
        min_radius: smallest radius in um.
        spacings: space between the center of neighboring waveguides in um.
        straight: factory to generate the straight segments.
        bend: factory to generate the bend segments.
        bend_s: factory to generate the s-bend segments.
        cross_section: cross-section of the waveguides.
        cross_section_s: cross-section of the s bend waveguide (optional).
        extra_90_deg_bend: if True, we add an additional straight + 90 degree bent at the output, so the output port is looking down.
        allow_min_radius_violation: if True, will allow the s-bend to have a smaller radius than the minimum radius.

    Notes:
        A racetrack spiral: from each end of a `bend_s`, a series of 180-degree
        bends and `straight`s, one per spacing. `extra_90_deg_bend` adds a 90-degree
        bend at the second output so it faces down.
    """
    return cf.spiral_racetrack(
        straight_length=straight_length,
        min_radius=min_radius,
        spacings=spacings,
        straight=straight,
        bend=bend,
        bend_s=bend_s,
        cross_section=cross_section,
        cross_section_s=cross_section_s,
        extra_90_deg_bend=extra_90_deg_bend,
        allow_min_radius_violation=allow_min_radius_violation,
    )


@gf.cell
def _electrical_straight(
    length: float = 10.0, cross_section: gf.cross_section.CrossSectionSpec = "npp"
) -> gf.Component:
    """A straight on an electrical profile, ports `e1` (west) and `e2` -- what
    gdsfactory9's `straight` names its ports on a non-optical cross-section."""
    return cf._electrical_straight(length=length, cross_section=cross_section)


@gf.cell
def spiral_racetrack_heater_metal(
    min_radius: float | None = 10.0,
    straight_length: float = 30.0,
    spacing: float = 2.0,
    num: int = 8,
    straight: gt.ComponentSpecOrComponent = "straight",
    bend: gt.ComponentSpecOrComponent = "bend_euler",
    bend_s: gt.ComponentSpecOrComponent = "bend_s",
    waveguide_cross_section: gf.cross_section.CrossSectionSpec = "strip",
    heater_cross_section: gf.cross_section.CrossSectionSpec = "heater_metal",
    via_stack: gt.ComponentSpecOrComponent = "via_stack_heater_mtop",
) -> gf.Component:
    """Returns spiral racetrack with a heater above.

    based on <https://doi.org/10.1364/OL.400230> .

    Args:
        min_radius: smallest radius. Defaults to the radius of the cross-section.
        straight_length: length of the straight segments.
        spacing: space between the center of neighboring waveguides.
        num: number of loops.
        straight: factory to generate the straight segments.
        bend: factory to generate the bend segments.
        bend_s: factory to generate the s-bend segments.
        waveguide_cross_section: cross-section of the waveguides.
        heater_cross_section: cross-section of the heater.
        via_stack: via stack to connect the heater to the metal layer.

    Notes:
        A racetrack spiral with a metal heater above it (gdsfactory9's
        `spiral_racetrack_heater_metal`): a 180-degree `bend_euler` on the
        `heater_cross_section` profile joined to a heater straight at each spiral port,
        with a via stack at each heater end (`top_`/`bot_` ports).

        `waveguide_cross_section`, `heater_cross_section` and `via_stack` are the
        process the cell is drawn in: a called-out PDK hands its own, so the internal
        spiral and heater stack are drawn on that PDK's layers rather than the library's.
    """
    return cf.spiral_racetrack_heater_metal(
        min_radius=min_radius,
        straight_length=straight_length,
        spacing=spacing,
        num=num,
        straight=straight,
        bend=bend,
        bend_s=bend_s,
        waveguide_cross_section=waveguide_cross_section,
        heater_cross_section=heater_cross_section,
        via_stack=via_stack,
        _electrical_straight="_electrical_straight",
        bend_euler="bend_euler",
        spiral_racetrack="spiral_racetrack",
    )


@gf.cell
def spiral_racetrack_heater_doped(
    min_radius: float | None = 10.0,
    straight_length: float = 30.0,
    spacing: float = 2.0,
    num: int = 8,
    straight: gt.ComponentSpecOrComponent = "straight",
    bend: gt.ComponentSpecOrComponent = "bend_euler",
    bend_s: gt.ComponentSpecOrComponent = "bend_s",
    waveguide_cross_section: gf.cross_section.CrossSectionSpec = "strip",
    heater_cross_section: gf.cross_section.CrossSectionSpec = "npp",
) -> gf.Component:
    """Returns spiral racetrack with a heater between the loops.

    based on <https://doi.org/10.1364/OL.400230> but with the heater between the loops.

    Args:
        min_radius: smallest radius in um. Defaults to the radius of the cross-section.
        straight_length: length of the straight segments in um.
        spacing: space between the center of neighboring waveguides in um.
        num: number.
        straight: factory to generate the straight segments.
        bend: factory to generate the bend segments.
        bend_s: factory to generate the s-bend segments.
        waveguide_cross_section: cross-section of the waveguides.
        heater_cross_section: cross-section of the heater.

    Notes:
        A racetrack spiral with a doped heater between its loops (gdsfactory9's
        `spiral_racetrack_heater_doped`): an `npp` straight joined to each spiral
        port, flipped 180 degrees about it (kfactory's `copy_polar`) and shifted
        half the spiral width, re-exported as `top_`/`bot_` ports.

        `straight`/`bend`/`bend_s` and `waveguide_cross_section` are the spiral's
        factories and profile; `heater_cross_section` is the heater's, as
        gdsfactory9's.
    """
    return cf.spiral_racetrack_heater_doped(
        min_radius=min_radius,
        straight_length=straight_length,
        spacing=spacing,
        num=num,
        straight=straight,
        bend=bend,
        bend_s=bend_s,
        waveguide_cross_section=waveguide_cross_section,
        heater_cross_section=heater_cross_section,
        _electrical_straight="_electrical_straight",
        spiral_racetrack="spiral_racetrack",
    )


@gf.cell
def spiral_racetrack_fixed_length(
    length: float = 1000.0,
    in_out_port_spacing: float = 150.0,
    n_straight_sections: int = 8,
    min_radius: float | None = 10.0,
    min_spacing: float = 5.0,
    straight: gt.ComponentSpecOrComponent = "straight",
    bend: gt.ComponentSpecOrComponent = "bend_circular",
    bend_s: gt.ComponentSpecOrComponent = "bend_s",
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
    cross_section_s: gf.cross_section.CrossSectionSpec = "",
) -> gf.Component:
    """Returns Racetrack-Spiral with a specified total length.

    The input and output ports are aligned in y. This class is meant to
    be used for generating interferometers with long waveguide lengths, where
    the most important parameter is the length difference between the arms.

    Args:
        length: total length of the spiral from input to output ports in um.
        in_out_port_spacing: spacing between input and output ports of the spiral in um.
        n_straight_sections: total number of straight sections for the racetrack spiral. Has to be even.
        min_radius: smallest radius in um.
        min_spacing: minimum center-center spacing between adjacent waveguides.
        straight: factory to generate the straight segments.
        bend: factory to generate the bend segments.
        bend_s: factory to generate the s-bend segments.
        cross_section: cross-section of the waveguides.
        cross_section_s: cross-section of the s bend waveguide (optional).

    Notes:
        A racetrack spiral of a fixed total length, as gdsfactory9's
        `spiral_racetrack_fixed_length`.
    """
    return cf.spiral_racetrack_fixed_length(
        length=length,
        in_out_port_spacing=in_out_port_spacing,
        n_straight_sections=n_straight_sections,
        min_radius=min_radius,
        min_spacing=min_spacing,
        straight=straight,
        bend=bend,
        bend_s=bend_s,
        cross_section=cross_section,
        cross_section_s=cross_section_s,
        spiral_racetrack="spiral_racetrack",
    )
