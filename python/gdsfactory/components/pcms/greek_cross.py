from collections.abc import Sequence

import gdsfactory as gf
import gdsfactory.component_functions as cf
import gdsfactory.typings as gt

__all__ = ["greek_cross", "greek_cross_with_pads"]


@gf.cell
def _electrical_cross(length: float, width: float, layer: gt.LayerSpec) -> gf.Component:
    """A `cross` with the four electrical end ports gdsfactory9's `cross`
    carries (`port_type="electrical"`)."""
    return cf._electrical_cross(length=length, width=width, layer=layer)


@gf.cell
def greek_cross(
    length: float = 30.0,
    layers: Sequence[gt.LayerSpec] = ("WG", "N"),
    widths: Sequence[float] = (2.0, 3.0),
    offsets: Sequence[float] | None = None,
    via_stack: gt.ComponentSpecOrComponent = "via_stack_npp_m1",
    layer_index: int = 0,
) -> gf.Component:
    """Simple greek cross with via stacks at the endpoints.

    Process control monitor for dopant sheet resistivity and linewidth variation.

    Args:
        length: length of cross arms.
        layers: list of layers.
        widths: list of widths (same order as layers).
        offsets: how much to extend each layer beyond the cross length negative shorter, positive longer.
        via_stack: via component to attach to the cross.
        layer_index: index of the layer to connect the via_stack to.

    ```text
            via_stack
            <------->
            _________       length          ________
            |       |<-------------------->|        |
        2x  |       |     |   ↓       |<-->|        |
            |       |======== width =======|        |
            |_______|<--> |   ↑       |<-->|________|
                    offset            offset
    ```


    References:
    - Walton, Anthony J.. “MICROELECTRONIC TEST STRUCTURES.” (1999).
    - W. Versnel, Analysis of the Greek cross, a Van der Pauw structure with finite
      contacts, Solid-State Electronics, Volume 22, Issue 11, 1979, Pages 911-914,
      ISSN 0038-1101, <https://doi.org/10.1016/0038-1101>(79)90061-3.
    - S. Enderling et al., "Sheet resistance measurement of non-standard cleanroom
      materials using suspended Greek cross test structures," IEEE Transactions on
      Semiconductor Manufacturing, vol. 19, no. 1, pp. 2-9, Feb. 2006,
      doi: 10.1109/TSM.2005.863248.
    - <https://download.tek.com/document/S530_VanDerPauwSheetRstnce.pdf>

    Notes:
        A dopant-sheet-resistivity cross: a `cross` on each of `layers` (with
        their `widths` and `offsets`), with a `via_stack` at each end of the
        `layer_index`-th.
    """
    return cf.greek_cross(
        length=length,
        layers=layers,
        widths=widths,
        offsets=offsets,
        via_stack=via_stack,
        layer_index=layer_index,
        _electrical_cross="_electrical_cross",
    )


@gf.cell(symbol="greek-cross")
def greek_cross_with_pads(
    pad: gt.ComponentSpecOrComponent = "pad",
    pad_pitch: float = 150.0,
    greek_cross_component: gt.ComponentSpecOrComponent = "greek_cross",
    pad_via: gt.ComponentSpecOrComponent = "via_stack_m1_mtop",
    cross_section: gf.cross_section.CrossSectionSpec = {
        "cross_section": "metal_routing",
        "settings": {"layer": "M1"},
    },
    pad_port_name: str = "e4",
) -> gf.Component:
    """A `greek_cross` under four probe pads, each pad wired to the cross by a
    `route_single_electrical`.

    Args:
        pad: the pad component.
        pad_pitch: pitch between the pads.
        greek_cross_component: the greek cross to wire.
        pad_via: via stack connecting each pad.
        cross_section: cross-section for the electrical route.
        pad_port_name: the pad's port to route from.
    """
    return cf.greek_cross_with_pads(
        pad=pad,
        pad_pitch=pad_pitch,
        greek_cross_component=greek_cross_component,
        pad_via=pad_via,
        cross_section=cross_section,
        pad_port_name=pad_port_name,
    )
