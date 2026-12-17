from collections.abc import Sequence

import gdsfactory as gf
import gdsfactory.component_functions as cf
import gdsfactory.typings as gt

__all__ = ["resistance_sheet"]


@gf.cell
def resistance_sheet(
    width: float = 10.0,
    layers: Sequence[gt.LayerSpec] = ("HEATER",),
    layer_offsets: Sequence[float] = (0, 0.2),
    pad: gt.ComponentSpecOrComponent = "via_stack_heater_mtop",
    pad_size: tuple[float, float] = (50.0, 50.0),
    pad_pitch: float = 100.0,
    ohms_per_square: float | None = None,
    pad_port_name: str = "e4",
) -> gf.Component:
    """Returns Sheet resistance.

    keeps connectivity for pads and first layer in layers

    Args:
        width: in um.
        layers: for the middle part.
        layer_offsets: from edge, positive: over, negative: inclusion.
        pad: function to create a pad.
        pad_size: in um.
        pad_pitch: in um.
        ohms_per_square: optional sheet resistance to compute info.resistance.
        pad_port_name: port name for the pad.

    Notes:
        A sheet-resistance monitor: a `compass` bar of `width` between two `pad`s
        of `pad_size`, `pad_pitch` apart, on each of `layers` grown by
        `layer_offsets`.
    """
    return cf.resistance_sheet(
        width=width,
        layers=layers,
        layer_offsets=layer_offsets,
        pad=pad,
        pad_size=pad_size,
        pad_pitch=pad_pitch,
        ohms_per_square=ohms_per_square,
        pad_port_name=pad_port_name,
        compass=gf.c.compass,
    )
