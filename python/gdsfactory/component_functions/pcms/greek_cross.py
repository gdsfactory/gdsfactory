"""pcms.greek_cross: gdsfactory-compatible cells rebuilt with gdsfactory10."""

from collections.abc import Sequence

import gdsfactory as gf
import gdsfactory.routing as routing
import gdsfactory.typings as gt
from gdsfactory.component_functions.layers import get_layer

__all__ = ["greek_cross", "greek_cross_with_pads"]


def _electrical_cross(length: float, width: float, layer: gt.LayerSpec) -> gf.Component:
    """A `cross` with the four electrical end ports gdsfactory9's `cross`
    carries (`port_type="electrical"`)."""
    lay = get_layer(layer)
    c = gf.Component("greek_cross_arm")
    c.add_rectangle(lay, -width / 2, -length / 2, width / 2, length / 2)
    c.add_rectangle(lay, -length / 2, -width / 2, length / 2, width / 2)
    c.add_port("e1", -length / 2, 0, 180, gf.rect(lay, width))
    c.add_port("e2", 0, length / 2, 90, gf.rect(lay, width))
    c.add_port("e3", length / 2, 0, 0, gf.rect(lay, width))
    c.add_port("e4", 0, -length / 2, 270, gf.rect(lay, width))
    return c


def greek_cross(
    length: float = 30.0,
    layers: Sequence[gt.LayerSpec] = ("WG", "N"),
    widths: Sequence[float] = (2.0, 3.0),
    offsets: Sequence[float] | None = None,
    via_stack: gt.ComponentSpecOrComponent = "via_stack_npp_m1",
    layer_index: int = 0,
    *,
    _electrical_cross: gt.ComponentSpecOrComponent,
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
    offsets = offsets or (0.0,) * len(layers)
    c = gf.Component("greek_cross")
    cross_ref = None
    for index, (layer, width, offset) in enumerate(zip(layers, widths, offsets)):
        ref = c << gf.get_cell(_electrical_cross)(length + 2 * offset, width, layer)
        if index == layer_index:
            cross_ref = ref
    for port in cross_ref.ports:
        via = c << gf.get_cell(via_stack)()
        via.connect("e1", port, allow_layer_mismatch=True, allow_width_mismatch=True)
        c.add_port(port.name, port=via["e3"])
    c.flatten()
    for name in c.ports.names():
        c.add_pin(name, [name])
    return c


def _as_component(spec: gt.ComponentSpecOrComponent) -> gf.Component:
    """A built component as-is, or a factory name resolved through the store."""
    if isinstance(spec, gf.Component):
        return spec
    return gf.get_component(spec)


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

    cross_section = gf.get_cross_section(cross_section)
    pad_via = gf.get_component(pad_via)

    greek_cross_component = gf.get_component(greek_cross_component)

    pad = gf.get_component(pad)

    pad = _as_component(pad)
    greek_cross_component = _as_component(greek_cross_component)
    pad_via = _as_component(pad_via)

    c = gf.Component("greek_cross_with_pads")

    cross_ref = c << greek_cross_component
    cross_ref.x = 2 * pad_pitch - (pad_pitch - pad.info["size"][0]) / 2

    cross_pad_via_port_pairs = {
        0: ("e1", "e2"),
        1: ("e4", "e2"),
        2: ("e2", "e4"),
        3: ("e3", "e4"),
    }

    for index in range(4):
        pad_ref = c << pad
        pad_ref.x = index * pad_pitch + pad_ref.xsize / 2
        via_ref = c << pad_via
        if index < 2:
            via_ref.connect(
                "e2",
                pad_ref["e4"],
                allow_layer_mismatch=True,
                allow_width_mismatch=True,
            )
        else:
            via_ref.connect(
                "e4",
                pad_ref["e2"],
                allow_layer_mismatch=True,
                allow_width_mismatch=True,
            )

        routing.route_single_electrical(
            c,
            cross_ref[cross_pad_via_port_pairs[index][0]],
            via_ref[cross_pad_via_port_pairs[index][1]],
            cross_section=cross_section,
            start_straight_length=5,
            end_straight_length=5,
        )
        c.add_port(f"e{index + 1}", port=pad_ref[pad_port_name])

    for name in c.ports.names():
        c.add_pin(name, [name])
    return c
