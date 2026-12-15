"""pcms.cutback_loss: gdsfactory-compatible cells rebuilt with gdsfactory10."""

from collections.abc import Sequence
from typing import Any

import gdsfactory as gf
import gdsfactory.typings as gt

__all__ = ["cutback_loss_spirals"]


def cutback_loss_spirals(
    spiral: gt.ComponentSpecOrComponent = "spiral",
    loss: Sequence[float] = (4.0, 7.0, 10.0),
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
    loss_dB_per_m: float = 300,
) -> list[Any]:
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
