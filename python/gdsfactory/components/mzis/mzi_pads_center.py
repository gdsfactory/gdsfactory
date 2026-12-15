import gdsfactory as gf
from gdsfactory.component_functions.mzis.mzi_pads_center import MziPadsCenterOptions
from gdsfactory.component_functions.xsections import metal_routing, strip
import gdsfactory.component_functions as cf
from typing import Unpack


@gf.cell(symbol="mzi-pads")
def mzi_pads_center(
    ps_top="straight_heater_metal",
    ps_bot="straight_heater_metal",
    mzi="mzi",
    pad="pad_small",
    length_x=500.0,
    length_y=40.0,
    mzi_sig_top="top_r_e2",
    mzi_gnd_top="top_l_e2",
    mzi_sig_bot="bot_l_e2",
    mzi_gnd_bot="bot_r_e2",
    pad_sig_bot="e1_1_1",
    pad_sig_top="e3_1_3",
    pad_gnd_bot="e4_1_2",
    pad_gnd_top="e2_1_2",
    delta_length=40.0,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
    cross_section_metal: gf.cross_section.CrossSectionSpec = "metal_routing",
    pad_pitch=100.0,
    auto_taper=False,
    **kwargs: Unpack[MziPadsCenterOptions],
):
    """Return Mzi phase shifter with pads in the middle.

    GND is the middle pad and is shared between top and bottom phase shifters.

    Args:
        ps_top: phase shifter top.
        ps_bot: phase shifter bottom.
        mzi: interferometer.
        pad: pad function.
        length_x: horizontal length.
        length_y: vertical length.
        mzi_sig_top: port name for top phase shifter signal. None if no connection.
        mzi_gnd_top: port name for top phase shifter GND. None if no connection.
        mzi_sig_bot: port name for top phase shifter signal. None if no connection.
        mzi_gnd_bot: port name for top phase shifter GND. None if no connection.
        pad_sig_bot: port name for top pad.
        pad_sig_top: port name for top pad.
        pad_gnd_bot: port name for top pad.
        pad_gnd_top: port name for top pad.
        delta_length: mzi length imbalance.
        cross_section: for the mzi.
        cross_section_metal: for routing metal.
        pad_pitch: pad pitch in um.
        auto_taper: add taper if cross_section width is different between mzi and pad.

    Notes:
        An mzi phase shifter with the pads in the middle (GND shared), as
        gdsfactory9's `mzi_pads_center`.
    """
    return cf.mzi_pads_center(
        ps_top=ps_top,
        ps_bot=ps_bot,
        mzi=mzi,
        pad=pad,
        length_x=length_x,
        length_y=length_y,
        mzi_sig_top=mzi_sig_top,
        mzi_gnd_top=mzi_gnd_top,
        mzi_sig_bot=mzi_sig_bot,
        mzi_gnd_bot=mzi_gnd_bot,
        pad_sig_bot=pad_sig_bot,
        pad_sig_top=pad_sig_top,
        pad_gnd_bot=pad_gnd_bot,
        pad_gnd_top=pad_gnd_top,
        delta_length=delta_length,
        cross_section=cross_section,
        cross_section_metal=cross_section_metal,
        pad_pitch=pad_pitch,
        auto_taper=auto_taper,
        array="array",
        **kwargs,
    )
