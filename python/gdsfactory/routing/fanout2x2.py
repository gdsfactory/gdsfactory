"""Fan a 2x2 component's ports out with four S-bends."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import gdsfactory.typings as gt
    from gdsfactory.typings import ComponentSpec, CrossSectionSpec, PortsFactory


import gdsfactory as gf
from gdsfactory._migration import mirrors

__all__ = ["fanout2x2"]


def _as_component(spec: gt.ComponentSpecOrComponent) -> gf.Component:
    """A component spec as a `Component`: itself, or a name/callable resolved."""
    if isinstance(spec, gf.Component):
        return spec
    return gf.get_component(spec)


@mirrors("gdsfactory.routing.fanout2x2")
def fanout2x2(
    component: ComponentSpec = "mmi2x2",
    port_spacing: float = 20.0,
    bend_length: float | None = None,
    npoints: int = 101,
    select_ports: PortsFactory | None = None,
    cross_section: CrossSectionSpec | None = None,
    port1: str = "o1",
    port2: str = "o2",
    port3: str = "o3",
    port4: str = "o4",
) -> gf.Component:
    """Legacy · gdsfactory9. Fan out a 2x2 component's ports with four S-bends.

    For new routes, plan with `gf.plan` and call the materializer: `mat(c, spines)`.

    The four S-bends are `bend_s` cells (`size=(bend_length, port_spacing/2 -
    p_e1.y)`), each connected to one of the component's ports; the far ends
    become the returned component's `o1`..`o4`.

    Args:
        component: to fanout.
        port_spacing: for the returned component.
        bend_length: length of the bend (defaults to port_spacing).
        npoints: for sbend.
        select_ports: function to select optical_ports ports.
        cross_section: cross_section spec.
        port1: bottom west port.
        port2: top west port.
        port3: top east port.
        port4: bottom east port.

    Returns:
        Result of type `'gdsfactory.Component'`.

    Example:
        ```gdsf
        # Legacy · gdsfactory9
        import gdsfactory as gf

        c = gf.routing.fanout2x2(gf.components.mmi2x2(), port_spacing=20.0)
        c.plot()
        ```
    """
    c = gf.Component("fanout2x2")
    resolved = _as_component(component)
    ref = c << resolved
    ref.movey(-ref.y)

    if bend_length is None:
        bend_length = port_spacing
    dx = bend_length
    y = port_spacing / 2.0

    p_w0 = ref.ports[port1]
    p_w1 = ref.ports[port2]
    p_e1 = ref.ports[port3]
    p_e0 = ref.ports[port4]

    dy = y - p_e1.center[1]

    bend_kwargs = {"size": (dx, dy), "npoints": npoints}
    if cross_section is not None:
        bend_kwargs["cross_section"] = cross_section
    bend = gf.get_component("bend_s", **bend_kwargs)

    b_tr = c << bend
    b_br = c << bend
    b_tl = c << bend
    b_bl = c << bend

    b_tr.connect(port1, p_e1)
    b_br.connect(port1, p_e0, mirror=True)
    b_tl.connect(port1, p_w1, mirror=True)
    b_bl.connect(port1, p_w0)

    c.add_port(port1, port=b_bl.ports["o2"])
    c.add_port(port2, port=b_tl.ports["o2"])
    c.add_port(port3, port=b_tr.ports["o2"])
    c.add_port(port4, port=b_br.ports["o2"])

    # Ports that are not optical are copied through.
    routed = {port1, port2, port3, port4}
    if select_ports is not None:
        optical = {port.name for port in select_ports(ref.ports)}
    else:
        optical = set(ref.ports.names())
    for port in ref.ports:
        if port.name not in optical and port.name not in routed:
            c.add_port(port.name, port=port)

    c.copy_child_info(resolved)
    return c
