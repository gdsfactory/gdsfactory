import gdsfactory as gf
from gdsfactory.component_functions._geometry import electrical_port
from gdsfactory.component_functions.layers import get_layer
from gdsfactory.component_functions.mems._helpers import _box
import gdsfactory.component_functions as cf


@gf.cell
def folded_spring(
    beam_width=0.5,
    beam_length=20.0,
    n_folds=4,
    fold_gap=1.0,
    anchor_width=5.0,
    anchor_length=3.0,
    layer="WG",
    port_type="electrical",
):
    """Returns a folded flexure spring (serpentine meander).

    Alternating horizontal beams connected at their ends forming a
    serpentine pattern. Starts at a bottom anchor and ends at a top anchor.

    Args:
        beam_width: width of each beam segment.
        beam_length: length of each horizontal beam segment.
        n_folds: number of horizontal beam segments.
        fold_gap: vertical gap between adjacent beams.
        anchor_width: width (horizontal) of the anchor pads.
        anchor_length: length (vertical) of the anchor pads.
        layer: layer spec.
        port_type: port type for electrical ports.

    Notes:
        A serpentine of `n_folds` beams from an anchor below the origin (`e1`)
        to an anchor on top (`e2`).
    """
    return cf.folded_spring(
        beam_width=beam_width,
        beam_length=beam_length,
        n_folds=n_folds,
        fold_gap=fold_gap,
        anchor_width=anchor_width,
        anchor_length=anchor_length,
        layer=layer,
        port_type=port_type,
    )
