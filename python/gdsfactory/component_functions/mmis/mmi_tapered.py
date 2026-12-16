"""mmis.mmi_tapered: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import gdsfactory as gf
import gdsfactory.typings as gt
from gdsfactory.component_functions._geometry import add_clockwise
from gdsfactory.component_functions.couplers._helpers import snap2
from gdsfactory.component_functions.tapers._helpers import core, profile

__all__ = ["mmi_tapered"]


def mmi_tapered(
    inputs: int = 1,
    outputs: int = 2,
    width: float | None = 0.0,
    width_taper_in: float = 2.0,
    length_taper_in: float = 1.0,
    width_taper_out: float | None = 0.0,
    length_taper_out: float | None = 0.0,
    width_taper: float = 1.0,
    length_taper: float = 10.0,
    length_taper_start: float | None = 0.0,
    length_taper_end: float | None = 0.0,
    length_mmi: float = 5.5,
    width_mmi: float = 5.0,
    width_mmi_inner: float | None = 0.0,
    gap_input_tapers: float = 0.25,
    gap_output_tapers: float = 0.25,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
    taper: gt.ComponentSpecOrComponent = "taper",
    input_positions: list[float] | None = None,
    output_positions: list[float] | None = None,
) -> gf.Component:
    """Mxn MultiMode Interferometer (MMI).

    This is jut a more general version of the mmi component.
    Make sure you simulate and optimize the component before using it.

    Args:
        inputs: number of inputs.
        outputs: number of outputs.
        width: input and output straight width. Defaults to cross_section.
        width_taper_in: interface between input straights and mmi region.
        length_taper_in: into the mmi region.
        width_taper_out: interface between mmi region and output straights.
        length_taper_out: into the mmi region.
        width_taper: interface between mmi region and output straights.
        length_taper: into the mmi region.
        length_taper_start: length of the taper at the start. Defaults to length_taper.
        length_taper_end: length of the taper at the end. Defaults to length_taper.
        length_mmi: in x direction.
        width_mmi: in y direction.
        width_mmi_inner: allows adding a different width for the inner mmi region.
        gap_input_tapers: gap between input tapers from edge to edge.
        gap_output_tapers: gap between output tapers from edge to edge.
        cross_section: specification (CrossSection, string or dict).
        taper: taper function.
        input_positions: optional positions of the inputs.
        output_positions: optional positions of the outputs.

    ```text
                                       ┌───────────┐
                                       │           ├───────────────┐
                                       │           │               ├────────────┐
               width_taper             │           │               │            │
                    ▲ ┌────────────────┤           │               ├────────────┘
                    │ │                │           ├───────────────┘
        ┌───────────┼─┤                │           │
        │           │ │                │           │
        ◄───────────┼─►                │           ├───────────────┐
        └───────────┼─┐                │           │               ├─────────────┐
                    ▼ └────────────────┤           │               │             │
                      ◄───────────────►│           │               ├─────────────┘
        length_taper    length_taper_in│           ├───────────────┘ length_taper
        ◄────────────►                 └───────────┘◄────────────►  ◄────────────►
            start                                  length_taper_out      end
                                       ◄───────────►
                                        length_mmi
    ```

    Notes:
        An MMI whose section narrows (or widens) to `width_mmi_inner` at its
        middle, with two tapers on each port: the profile to `width_taper`, then
        to `width_taper_in` (`_out`) at the section. Ports are spread evenly
        (`input_positions`/`output_positions` override the spacing) and named
        clockwise. A width or length of 0 means gdsfactory9's default for it.
    """
    cross_section = gf.get_cross_section(cross_section)
    c = gf.Component("mmi_tapered")
    gap_input_tapers, gap_output_tapers = (
        snap2(gap_input_tapers),
        snap2(gap_output_tapers),
    )
    _, core_width = core(cross_section)
    width = width or core_width
    width_taper_out = width_taper_out or width_taper_in
    taper_in = gf.get_cell(taper)(
        length=length_taper_in,
        width1=width_taper,
        width2=width_taper_in,
        cross_section=cross_section,
    )
    taper_out = gf.get_cell(taper)(
        length=length_taper_out or length_taper_in,
        width1=width_taper,
        width2=width_taper_out,
        cross_section=cross_section,
    )
    taper_start = gf.get_cell(taper)(
        length=length_taper_start or length_taper,
        width1=width,
        width2=width_taper,
        cross_section=cross_section,
    )
    taper_end = gf.get_cell(taper)(
        length=length_taper_end or length_taper,
        width1=width,
        width2=width_taper,
        cross_section=cross_section,
    )
    width_mmi_inner = width_mmi_inner or width_mmi
    left = c << gf.get_cell(taper)(
        length=length_mmi / 2,
        width1=width_mmi,
        width2=width_mmi_inner,
        cross_section=cross_section,
    )
    (
        c
        << gf.get_cell(taper)(
            length=length_mmi / 2,
            width1=width_mmi_inner,
            width2=width_mmi,
            cross_section=cross_section,
        )
    ).connect("o1", left["o2"])
    spacing_in, spacing_out = (
        gap_input_tapers + width_taper_in,
        gap_output_tapers + width_taper_out,
    )
    sides = gf.Component("mmi_tapered_sides")
    ins = (
        input_positions
        if input_positions is not None
        else [-(inputs - 1) * spacing_in / 2 + i * spacing_in for i in range(inputs)]
    )
    outs = (
        output_positions
        if output_positions is not None
        else [
            -(outputs - 1) * spacing_out / 2 + i * spacing_out for i in range(outputs)
        ]
    )
    for i, y in enumerate(ins):
        sides.add_port(f"in_{i}", 0, y, 180, profile(cross_section, width_taper_in))
    for i, y in enumerate(outs):
        sides.add_port(
            f"out_{i}", length_mmi, y, 0, profile(cross_section, width_taper_out)
        )
    ports = []
    for side in sides.ports:
        inner, outer = (
            (taper_in, taper_start)
            if side.name.startswith("in")
            else (taper_out, taper_end)
        )
        near = (c << inner).connect("o2", side, allow_width_mismatch=True)
        far = (c << outer).connect("o2", near["o1"], allow_width_mismatch=True)
        ports.append(far["o1"])
    add_clockwise(c, ports)
    # gdsfactory flattens here, so the netlist records no instances.
    c.flatten()
    return c
