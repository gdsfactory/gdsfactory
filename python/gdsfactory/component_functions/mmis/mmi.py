"""mmis.mmi: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import gdsfactory as gf
import gdsfactory.typings as gt
from gdsfactory.component_functions.couplers._helpers import snap2
from gdsfactory.component_functions.mmis._helpers import _mmi

__all__ = ["mmi"]


def mmi(
    inputs: int = 1,
    outputs: int = 4,
    width: float | None = 0.0,
    width_taper: float = 1.0,
    length_taper: float = 10.0,
    length_mmi: float = 5.5,
    width_mmi: float = 5.0,
    gap_input_tapers: float = 0.25,
    gap_output_tapers: float = 0.25,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
    taper: gt.ComponentSpecOrComponent = "taper",
    straight: gt.ComponentSpecOrComponent = "straight",
    input_positions: list[float] | None = None,
    output_positions: list[float] | None = None,
) -> gf.Component:
    r"""Mxn MultiMode Interferometer (MMI).

    Args:
        inputs: number of inputs.
        outputs: number of outputs.
        width: input and output straight width. Defaults to cross_section.
        width_taper: interface between input straights and mmi region.
        length_taper: into the mmi region.
        length_mmi: in x direction.
        width_mmi: in y direction.
        gap_input_tapers: gap between input tapers from edge to edge.
        gap_output_tapers: gap between output tapers from edge to edge.
        cross_section: specification (CrossSection, string or dict).
        taper: taper function.
        straight: straight function.
        input_positions: optional positions of the inputs.
        output_positions: optional positions of the outputs.

    ```text
                   length_mmi
                    <------>
                    ________
                   |        |
                __/          \__
            o2  __            __  o3
                  \          /_ _ _ _
                  |         | _ _ _ _| gap_output_tapers
                __/          \__
            o1  __            __  o4
                  \          /
                   |________|
                 | |
                 <->
            length_taper
    ```

    Notes:
        An `inputs` x `outputs` MMI with evenly spaced ports (`input_positions`/
        `output_positions` override the spacing), named clockwise: inputs bottom to
        top, then outputs top to bottom; the section is the `straight` spec at
        `width_mmi`.
    """
    cross_section = gf.get_cross_section(cross_section)
    spacing_in = snap2(gap_input_tapers) + width_taper
    spacing_out = snap2(gap_output_tapers) + width_taper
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
    return _mmi(
        "mmi",
        ins,
        outs,
        width,
        width_taper,
        length_taper,
        length_mmi,
        width_mmi,
        cross_section,
        taper,
        straight,
    )
