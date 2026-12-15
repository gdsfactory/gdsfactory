"""pcms.cutback_loss: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import gdsfactory as gf

from gdsfactory.component_functions.xsections import strip


def cutback_loss_spirals(
    spiral="spiral", loss=(4.0, 7.0, 10.0), cross_section="strip", loss_dB_per_m=300
):
    """Returns a list of spirals.

    Args:
        spiral: spiral factory.
        loss: list of target loss in dB.
        cross_section: strip or rib.
        loss_dB_per_m: loss per meter.

    Notes:
        A list of `spiral`s, one per target `loss` in dB, each as long as its
        loss needs at `loss_dB_per_m` (gdsfactory9's `cutback_loss_spirals`, whose
        `loss_dB / loss_dB_per_m` metres is converted to microns).
    """
    cross_section = gf.get_cross_section(cross_section)
    lengths = [loss_dB / loss_dB_per_m * 1e6 for loss_dB in loss]
    return [
        gf.get_component(spiral, length=length, cross_section=cross_section)
        for length in lengths
    ]
