from __future__ import annotations

__all__ = ["taper_cross_section"]

from typing import Literal

import gdsfactory as gf
from gdsfactory.component import Component
from gdsfactory.component_functions._get_component import get_component
from gdsfactory.typings import CrossSectionSpec, LayerSpec, LayerSpecs, WidthTypes


def taper_cross_section(
    cross_section1: CrossSectionSpec = "strip_rib_tip",
    cross_section2: CrossSectionSpec = "rib2",
    length: float = 10,
    npoints: int = 100,
    linear: bool = False,
    width_type: WidthTypes = "sine",
    exclude_layers: LayerSpecs | None = None,
    unpaired: Literal["drop", "tip", "error"] = "drop",
    tip_width: float | dict[str, float] | None = None,
) -> Component:
    r"""Returns taper transition between cross_section1 and cross_section2.

    Args:
        cross_section1: start cross_section factory.
        cross_section2: end cross_section factory.
        length: transition length.
        npoints: number of points.
        linear: shape of the transition, sine when False.
        width_type: shape of the transition ONLY IF linear is False
        exclude_layers: layers to exclude from the transition.
            Sections on these layers will be omitted from the component.
        unpaired: how to handle strips that have no partner on the same layer in
            the other cross_section. 'drop' omits them with a warning, 'tip' tapers
            them to (or from) a tip of tip_width, 'error' raises.
        tip_width: tip width in um for unpaired strips when unpaired='tip'.
            A float for every layer, or a mapping from layer name to width.

    ```text
                           _____________________
                          /
                  _______/______________________
                        /
       cross_section1  |        cross_section2
                  ______\_______________________
                         \
                          \_____________________
    ```


    """
    x1 = gf.get_cross_section(cross_section1)
    x2 = gf.get_cross_section(cross_section2)

    skipped: list[int] = []
    skipped2: list[int] = []
    if exclude_layers:
        layers: list[LayerSpec] = (
            list(exclude_layers)
            if isinstance(exclude_layers, (list, tuple))
            and not (len(exclude_layers) == 2 and isinstance(exclude_layers[0], int))
            else [exclude_layers]  # type: ignore[list-item]
        )
        excluded = {gf.get_layer(layer) for layer in layers}

        skipped = [
            i
            for i, s in enumerate(x1.get_sections())
            if gf.get_layer(s.layer) in excluded
        ]
        skipped2 = [
            j
            for j, s in enumerate(x2.get_sections())
            if gf.get_layer(s.layer) in excluded
        ]

    if x1 == x2 and not exclude_layers:
        return get_component("straight", length=length, cross_section=x1)

    transition = gf.path.transition(
        cross_section1=x1,
        cross_section2=x2,
        width_type="linear" if linear else width_type,
        offset_type="linear" if linear else width_type,
        unpaired=unpaired,
        tip_width=tip_width,
    )
    taper_path = gf.path.straight(length=length, npoints=npoints)

    c = gf.Component()
    ref = c << gf.path.extrude_transition(
        taper_path,
        transition=transition,
        skip_transition=skipped,
        skip_transition2=skipped2,
    )
    c.add_ports(ref.ports)
    c.add_route_info(cross_section=x1, length=length, taper=True)
    c.flatten()
    return c
