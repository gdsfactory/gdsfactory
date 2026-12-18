"""pads.pad_gsg: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import gdsfactory as gf
import gdsfactory.typings as gt
from gdsfactory.component_functions._geometry import sweep
from gdsfactory.component_functions.layers import get_layer

__all__ = ["pad_gs", "pad_gsg", "pad_gsg_open", "pad_gsg_short"]


def pad_gs(
    length: float = 100.0, cross_section: gf.cross_section.CrossSectionSpec = "gs"
) -> gf.Component:
    """Returns a ground-signal pad.

    Args:
        length: length of the GS transmission line, in um.
        cross_section: GS cross_section spec.

    Notes:
        A ground-signal line `length` long: a straight on the `gs` profile,
        ports `e1` west and `e2` east.
    """
    cross_section = gf.get_cross_section(cross_section)
    c = gf.Component("pad_gs")
    sweep(c, [(0, 0), (length, 0)], cross_section, 0, 0, ports=("e1", "e2"))
    return c


def pad_gsg(
    length: float = 100.0, cross_section: gf.cross_section.CrossSectionSpec = "gsg"
) -> gf.Component:
    """Returns a ground-signal-ground pad with electrical pins.

    Args:
        length: length of the GSG transmission line, in um.
        cross_section: GSG cross_section spec.

    Notes:
        A ground-signal-ground line `length` long: a straight on the `gsg`
        profile, ports `e1` west and `e2` east.
    """
    cross_section = gf.get_cross_section(cross_section)
    c = gf.Component("pad_gsg")
    sweep(c, [(0, 0), (length, 0)], cross_section, 0, 0, ports=("e1", "e2"))
    c.add_pin("e1", ["e1"])
    c.add_pin("e2", ["e2"])
    return c


def pad_gsg_short(
    size: tuple[float, float] = (22.0, 7.0),
    layer_metal: gt.LayerSpec = "MTOP",
    metal_spacing: float = 5.0,
    short: bool = True,
    pad: gt.ComponentSpecOrComponent = "pad",
    pad_pitch: float = 150.0,
    route_xsize: float = 50.0,
    *,
    array: gt.ComponentSpecOrComponent,
    rectangle: gt.ComponentSpecOrComponent,
) -> gf.Component:
    """Returns high speed GSG pads for calibrating the RF probes.

    Args:
        size: for the short.
        layer_metal: for the short.
        metal_spacing: in um.
        short: if False returns an open.
        pad: function for pad.
        pad_pitch: in um.
        route_xsize: in um.

    Notes:
        A ground-signal-ground pad for RF-probe calibration: two (three, when
        open) metal runs under a pad column, each wired with `route_quad`.
    """

    pad = gf.get_component(pad)

    import gdsfactory.routing as routing

    c = gf.Component("pad_gsg_short")
    layer = get_layer(layer_metal)
    via = gf.get_cell(rectangle)(size=(size[0], size[1]), layer=layer_metal)
    gnd_top = c << via
    if short:
        _ = c << via
    gnd_bot = c << via
    gnd_bot.ymax = via.ymin
    gnd_top.ymin = via.ymax
    gnd_top.movex(-metal_spacing)
    gnd_bot.movex(-metal_spacing)

    pads = c << gf.get_cell(array)(
        component=pad,
        columns=1,
        rows=3,
        column_pitch=0.0,
        row_pitch=pad_pitch,
        centered=True,
    )
    pads.xmin = via.xmax + route_xsize
    pads.y = 0

    routing.route_quad(c, gnd_bot["e4"], pads["e1_1_1"], layer=layer)
    routing.route_quad(c, gnd_top["e2"], pads["e1_3_1"], layer=layer)
    routing.route_quad(c, via.ports["e3"], pads["e1_2_1"], layer=layer)
    return c


def pad_gsg_open(
    size: tuple[float, float] = (22.0, 7.0),
    layer_metal: gt.LayerSpec = "MTOP",
    metal_spacing: float = 5.0,
    pad: gt.ComponentSpecOrComponent = "pad",
    pad_pitch: float = 150.0,
    route_xsize: float = 50.0,
    *,
    pad_gsg_short: gt.ComponentSpecOrComponent,
) -> gf.Component:
    """`pad_gsg_short` with the ground connection open.

    Args:
        size: for the short.
        layer_metal: for the short.
        metal_spacing: in um.
        pad: function for pad.
        pad_pitch: in um.
        route_xsize: in um.
    """

    pad = gf.get_component(pad)

    return gf.get_cell(pad_gsg_short)(
        size=size,
        layer_metal=layer_metal,
        metal_spacing=metal_spacing,
        short=False,
        pad=pad,
        pad_pitch=pad_pitch,
        route_xsize=route_xsize,
    )
