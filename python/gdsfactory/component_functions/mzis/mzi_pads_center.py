"""mzis.mzi_pads_center: gdsfactory-compatible cells rebuilt with gdsfactory10."""

from typing import TypedDict, Unpack

import gdsfactory as gf
import gdsfactory.typings as gt

__all__ = ["MziPadsCenterOptions", "mzi_pads_center"]


class MziPadsCenterOptions(TypedDict, total=False):
    """The `route_bundle_electrical` settings `mzi_pads_center` forwards.

    gdsfactory9's `mzi_pads_center` takes a bare `**kwargs`; gdsfactory10 declares the
    keys its bag accepts, so the accepted set is typed and discoverable.

    """

    layer: object
    width: float
    route_width: float
    start_straight_length: float
    end_straight_length: float
    separation: float
    sort_ports: bool
    taper: object


def mzi_pads_center(
    ps_top: gt.ComponentSpecOrComponent = "straight_heater_metal",
    ps_bot: gt.ComponentSpecOrComponent = "straight_heater_metal",
    pad: gt.ComponentSpecOrComponent = "pad_small",
    length_x: float = 500.0,
    length_y: float = 40.0,
    mzi_sig_top: str | None = "top_r_e2",
    mzi_gnd_top: str | None = "top_l_e2",
    mzi_sig_bot: str | None = "bot_l_e2",
    mzi_gnd_bot: str | None = "bot_r_e2",
    pad_sig_bot: str = "e1_1_1",
    pad_sig_top: str = "e3_1_3",
    pad_gnd_bot: str = "e4_1_2",
    pad_gnd_top: str = "e2_1_2",
    delta_length: float = 40.0,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
    cross_section_metal: gf.cross_section.CrossSectionSpec = "metal_routing",
    pad_pitch: float = 100.0,
    auto_taper: bool = False,
    *,
    mzi: gt.ComponentSpecOrComponent,
    array: gt.ComponentSpecOrComponent,
    **kwargs: Unpack[MziPadsCenterOptions],
) -> gf.Component:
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
    cross_section = gf.get_cross_section(cross_section)
    cross_section_metal = gf.get_cross_section(cross_section_metal)
    import gdsfactory.routing as routing

    c = gf.Component("mzi_pads_center")
    mzi_ps = gf.get_cell(mzi)(
        length_x=length_x,
        straight_x_top=ps_top,
        straight_x_bot=ps_bot,
        length_y=length_y,
        delta_length=delta_length,
        cross_section=cross_section,
        auto_rename_ports=False,
    )
    m = c << mzi_ps
    pad_component = gf.get_component(pad) if isinstance(pad, str) else pad
    pads = c << gf.get_cell(array)(
        component=pad_component, columns=3, rows=1, column_pitch=pad_pitch
    )
    pads.x = m.x
    pads.y = m.y

    for start_name, end_name in (
        (mzi_sig_bot, pad_sig_bot),
        (mzi_gnd_bot, pad_gnd_bot),
        (mzi_gnd_top, pad_gnd_top),
        (mzi_sig_top, pad_sig_top),
    ):
        if start_name:
            routing.route_bundle_electrical(
                c,
                m[start_name],
                pads[end_name],
                cross_section=cross_section_metal,
                auto_taper=auto_taper,
                **kwargs,
            )

    c.add_ports(m.ports)
    for name in c.ports.names():
        if name.startswith(("top_", "bot_")):
            c.add_pin(name, [name])
    return c
