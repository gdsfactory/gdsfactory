"""mmis.mmi_90degree_hybrid: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import gdsfactory as gf
import gdsfactory.typings as gt
from gdsfactory.component_functions.couplers._helpers import snap2
from gdsfactory.component_functions.tapers._helpers import profile
from gdsfactory.component_functions.xsections import strip

__all__ = ["mmi_90degree_hybrid"]


def mmi_90degree_hybrid(
    width: float = 0.5,
    width_taper: float = 1.7,
    length_taper: float = 40.0,
    length_mmi: float = 175.0,
    width_mmi: float = 10.0,
    gap_mmi: float = 0.8,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
    straight: gt.ComponentSpecOrComponent = "straight",
    *,
    taper: gt.ComponentSpecOrComponent,
) -> gf.Component:
    r"""90 degree hybrid based on a 4x4 MMI.

    Default values from Watanabe et al.,
    "Coherent few mode demultiplexer realized as a
    2D grating coupler array in silicon", Optics Express 28(24), 2020

    It could be interesting to consider the design in Guan et al.,
    "Compact and low loss 90° optical hybrid on a silicon-on-insulator
    platform", Optics Express 25(23), 2017

    Args:
        width: input and output straight width.
        width_taper: interface between input straights and mmi region.
        length_taper: into the mmi region.
        length_mmi: in x direction.
        width_mmi: in y direction.
        gap_mmi: (width_taper + gap between tapered wg)/2.
        cross_section: spec.
        straight: straight function.

    ```text
                   length_mmi
                    <------>
                    ________
                   |        |
                __/          \__
     signal_in  __            __  I_out1
                  \          /_ _ _ _
                  |         | _ _ _ _| gap_mmi
                  |          \__
                  |           __  Q_out1
                  |          /
                  |        |
                  |
                __/          \__
        LO_in   __            __  Q_out2
                  \          /_ _ _ _
                  |         | _ _ _ _| gap_mmi
                  |          \__
                  |           __  I_out2
                  |          /
                  | ________|
    ```


                 <->
            length_taper

    Notes:
        A 90-degree optical hybrid: a 2x4 MMI with inputs `signal_in` and
        `LO_in` and outputs `I_out1`, `Q_out1`, `Q_out2`, `I_out2`, each port
        tapered from `width` to `width_taper`.
    """
    cross_section = gf.get_cross_section(cross_section)
    c = gf.Component("mmi_90degree_hybrid")
    gap_mmi = snap2(gap_mmi)
    port_taper = gf.get_cell(taper)(
        length=length_taper,
        width1=width,
        width2=width_taper,
        cross_section=cross_section,
    )
    c << gf.get_cell(straight)(length=length_mmi, cross_section=strip(width=width_mmi))
    y_signal = gap_mmi * 3 / 2 + width_taper * 3 / 2
    y_lo = -gap_mmi / 2 - width_taper / 2
    edge = profile(cross_section, width_taper)
    sides = gf.Component("mmi_90degree_hybrid_sides")
    for name, x, y, angle in (
        ("signal_in", 0, y_signal, 180),
        ("LO_in", 0, y_lo, 180),
        ("I_out1", length_mmi, y_signal, 0),
        ("Q_out1", length_mmi, y_signal - gap_mmi - width_taper, 0),
        ("Q_out2", length_mmi, y_lo, 0),
        ("I_out2", length_mmi, y_lo - gap_mmi - width_taper, 0),
    ):
        sides.add_port(name, x, y, angle, edge)
    for side in sides.ports:
        ref = (c << port_taper).connect("o2", side)
        c.add_port(side.name, port=ref["o1"])
    # gdsfactory flattens here, so the netlist records no instances.
    c.flatten()
    return c
