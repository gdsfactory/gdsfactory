"""gdsfactory10's mirror of gdsfactory9's ``routing/add_electrical_pads_top.py``."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from typing import Literal

    from gdsfactory._gdsf import Component
    from gdsfactory.typings import ComponentSpec, Float2, LayerSpec, SelectPorts, Strs


from gdsfactory._migration import mirrors

__all__ = ["add_electrical_pads_top"]


@mirrors("gdsfactory.routing.add_electrical_pads_top.add_electrical_pads_top")
def add_electrical_pads_top(
    component: ComponentSpec,
    direction: Literal["top", "right"] = "top",
    spacing: Float2 = (0.0, 100.0),
    pad_array: ComponentSpec = "pad_array",
    select_ports: SelectPorts | None = None,
    port_names: Strs | None = None,
    layer: LayerSpec = "MTOP",
) -> Component:
    """Legacy · gdsfactory9. Route electrical ports to a pad array.

    For new routes, plan with `gf.plan` and call the materializer: `mat(c, spines)`.

    Re-modeled: `select_ports` defaults to gdsfactory10's cross-section-keyed selector,
    `pad_array` comes from the project's store, and `layer` is a `(layer,
    datatype)` pair (no PDK).

    Args:
        component: to route.
        direction: sets direction of the array (top or right).
        spacing: component to pad spacing.
        pad_array: function for pad_array.
        select_ports: function to select electrical ports.
        port_names: optional port names. Overrides select_ports.
        layer: for the routes.

    Returns:
        Resulting component.

    Example:
        ```gdsf
        # Legacy · gdsfactory9
        import gdsfactory as gf

        c = gf.routing.add_electrical_pads_top(gf.components.straight_heater_metal())
        c.plot()
        ```
    """
    from gdsfactory import Component
    from gdsfactory._resolve import get_component
    from gdsfactory.pdk import get_layer_tuple
    from gdsfactory.port import select_ports_electrical
    from gdsfactory.routing.route_quad import route_quad
    from gdsfactory.routing.sort_ports import sort_ports_x

    select_ports = select_ports or select_ports_electrical
    layer = get_layer_tuple(layer)
    c = Component()
    component = get_component(component)
    reference = c << component
    ports = [reference[name] for name in port_names] if port_names else None
    ports_electrical = ports or select_ports(list(reference.ports))
    if not ports_electrical:
        raise ValueError("No electrical ports found")

    if direction == "top":
        pads = c << get_component(
            pad_array, columns=len(ports_electrical), rows=1, port_orientation=270
        )
    elif direction == "right":
        pads = c << get_component(
            pad_array, columns=1, rows=len(ports_electrical), orientation=270
        )
    else:
        raise ValueError(f"Invalid direction {direction}")

    pads.x = reference.x + spacing[0]
    pads.ymin = reference.ymax + spacing[1]
    ports_pads = sort_ports_x(list(pads.ports))
    ports_component = sort_ports_x(ports_electrical)
    for p1, p2 in zip(ports_component, ports_pads):
        route_quad(c, p1, p2, layer=layer)

    c.add_ports(reference.ports)
    c.add_ports(pads.ports)
    c.copy_child_info(component)
    return c
