import gdsfactory as gf
import gdsfactory.component_functions as cf
import gdsfactory.typings as gt

__all__ = ["pad_gs", "pad_gsg", "pad_gsg_open", "pad_gsg_short"]


@gf.cell(symbol="pad-gs")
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
    return cf.pad_gs(length=length, cross_section=cross_section)


@gf.cell(symbol="pad-gsg")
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
    return cf.pad_gsg(length=length, cross_section=cross_section)


@gf.cell
def pad_gsg_short(
    size: tuple[float, float] = (22.0, 7.0),
    layer_metal: gt.LayerSpec = "MTOP",
    metal_spacing: float = 5.0,
    short: bool = True,
    pad: gt.ComponentSpecOrComponent = "pad",
    pad_pitch: float = 150.0,
    route_xsize: float = 50.0,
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
    return cf.pad_gsg_short(
        size=size,
        layer_metal=layer_metal,
        metal_spacing=metal_spacing,
        short=short,
        pad=pad,
        pad_pitch=pad_pitch,
        route_xsize=route_xsize,
        array="array",
        rectangle=gf.c.rectangle,
    )


@gf.cell
def pad_gsg_open(
    size: tuple[float, float] = (22.0, 7.0),
    layer_metal: gt.LayerSpec = "MTOP",
    metal_spacing: float = 5.0,
    pad: gt.ComponentSpecOrComponent = "pad",
    pad_pitch: float = 150.0,
    route_xsize: float = 50.0,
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
    return cf.pad_gsg_open(
        size=size,
        layer_metal=layer_metal,
        metal_spacing=metal_spacing,
        pad=pad,
        pad_pitch=pad_pitch,
        route_xsize=route_xsize,
        pad_gsg_short="pad_gsg_short",
    )
