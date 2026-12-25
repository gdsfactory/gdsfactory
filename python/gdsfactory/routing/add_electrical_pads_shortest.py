"""gdsfactory10's mirror of gdsfactory9's ``routing/add_electrical_pads_shortest.py``."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from gdsfactory._gdsf import Component
    from gdsfactory.typings import (
        AngleInDegrees,
        ComponentSpec,
        LayerSpec,
        PortsFactory,
        Size,
        Strs,
    )


from gdsfactory._migration import mirrors

__all__ = ["add_electrical_pads_shortest"]


@mirrors("gdsfactory.routing.add_electrical_pads_shortest.add_electrical_pads_shortest")
def add_electrical_pads_shortest(
    component: ComponentSpec = "wire_straight",
    pad: ComponentSpec = "pad",
    pad_port_spacing: float = 50.0,
    pad_size: Size | None = None,
    select_ports: PortsFactory | None = None,
    port_names: Strs | None = None,
    port_orientation: AngleInDegrees = 90,
    layer: LayerSpec = "M3",
) -> Component:
    """Legacy · gdsfactory9. Place a pad next to each electrical port.

    For new routes, plan with `gf.plan` and call the materializer: `mat(c, spines)`.

    Re-modeled: `select_ports` defaults to gdsfactory10's selector, `pad`/`component`
    come from the project's store, and `layer` is a `(layer, datatype)` pair.

    Args:
        component: to route.
        pad: pad element or function.
        pad_port_spacing: spacing between pad and port.
        pad_size: pad size.
        select_ports: function to select ports.
        port_names: optional port names. Overrides select_ports.
        port_orientation: in degrees.
        layer: for the routing.

    Returns:
        Resulting component.

    Example:
        ```gdsf
        # Legacy · gdsfactory9
        import gdsfactory as gf

        c = gf.routing.add_electrical_pads_shortest(gf.components.straight_heater_metal())
        c.plot()
        ```
    """
    from gdsfactory import Component
    from gdsfactory._resolve import get_component
    from gdsfactory.pdk import get_layer_tuple
    from gdsfactory.port import select_ports_electrical
    from gdsfactory.routing.route_quad import route_quad

    select_ports = select_ports or select_ports_electrical
    layer = get_layer_tuple(layer)
    c = Component()
    component = get_component(component)
    pad = (
        get_component(pad, size=pad_size)
        if pad_size is not None
        else get_component(pad)
    )
    reference = c << component
    ports = (
        [reference[name] for name in port_names]
        if port_names
        else select_ports(list(reference.ports))
    )

    for i, port in enumerate(ports):
        p = c << pad
        orientation = port.orientation
        if orientation == 0:
            p.x = port.x + pad_port_spacing
            p.y = port.y
            route_quad(c, port, p.ports["e1"], layer=layer)
        elif orientation == 180:
            p.x = port.x - pad_port_spacing
            p.y = port.y
            route_quad(c, port, p.ports["e3"], layer=layer)
        elif orientation == 90:
            p.y = port.y + pad_port_spacing
            p.x = port.x
            route_quad(c, port, p.ports["e4"], layer=layer)
        elif orientation == 270:
            p.y = port.y - pad_port_spacing
            p.x = port.x
            route_quad(c, port, p.ports["e2"], layer=layer)
        c.add_port(port=p.ports["pad"], name=f"elec-{component.name}-{i + 1}")

    c.add_ports(reference.ports)
    c.copy_child_info(component)
    return c
