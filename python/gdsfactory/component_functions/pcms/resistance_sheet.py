"""pcms.resistance_sheet: gdsfactory-compatible cells rebuilt with gdsfactory10."""

from collections.abc import Sequence

import gdsfactory as gf
import gdsfactory.typings as gt

__all__ = ["resistance_sheet"]


def resistance_sheet(
    width: float = 10.0,
    layers: Sequence[gt.LayerSpec] = ("HEATER",),
    layer_offsets: Sequence[float] = (0, 0.2),
    pad: gt.ComponentSpecOrComponent = "via_stack_heater_mtop",
    pad_size: tuple[float, float] = (50.0, 50.0),
    pad_pitch: float = 100.0,
    ohms_per_square: float | None = None,
    pad_port_name: str = "e4",
    *,
    compass: gt.ComponentSpecOrComponent,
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
    c = gf.Component("resistance_sheet")
    pad = gf.get_cell(pad)(size=(pad_size[0], pad_size[1]))
    length = pad_pitch - pad_size[0]
    compass_factory = gf.get_cell(compass)
    bar = c << compass_factory(
        size=(length + layer_offsets[0], width + layer_offsets[0]), layer=layers[0]
    )
    for layer, offset in zip(layers[1:], layer_offsets[1:]):
        c << compass_factory(
            size=(length + 2 * offset, width + 2 * offset), layer=layer
        )
    pad1 = (c << pad).connect(
        "e3", bar["e1"], allow_width_mismatch=True, allow_layer_mismatch=True
    )
    pad2 = (c << pad).connect(
        "e1", bar["e3"], allow_width_mismatch=True, allow_layer_mismatch=True
    )
    c.info["resistance"] = (ohms_per_square or 0) * length / width
    c.info["length"] = length
    c.info["width"] = width
    c.add_port("pad1", port=pad1[pad_port_name])
    c.add_port("pad2", port=pad2[pad_port_name])
    c.add_pin("pad1", ["pad1"])
    c.add_pin("pad2", ["pad2"])
    return c
