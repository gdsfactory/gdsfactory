import gdsfactory as gf
from gdsfactory.component_functions.shapes.compass import compass
from gdsfactory.component_functions.vias.via_stack import via_stack_heater_mtop
import gdsfactory.component_functions as cf


@gf.cell
def resistance_sheet(
    width=10.0,
    layers=("HEATER",),
    layer_offsets=(0, 0.2),
    pad="via_stack_heater_mtop",
    pad_size=(50.0, 50.0),
    pad_pitch=100.0,
    ohms_per_square=None,
    pad_port_name="e4",
):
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
        compass="compass",
    )
