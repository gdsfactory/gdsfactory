"""containers.add_termination: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import gdsfactory as gf
import gdsfactory.typings as gt

__all__ = ["add_termination"]


def add_termination(
    component: gt.ComponentSpecOrComponent = "straight",
    port_names: tuple[str, ...] | None = (),
    terminator: gt.ComponentSpecOrComponent = "taper_terminator",
    terminator_port_name: str | None = "",
) -> gf.Component:
    """Returns component with terminator on some ports.

    Args:
        component: to add terminator.
        port_names: ports to add terminator. None or empty for all of them.
        terminator: factory for the terminator.
        terminator_port_name: for the terminator to connect to the component ports.

    Notes:
        A copy of `component` with `terminator` on the named ports (all by
        default), as gdsfactory9's `add_termination`.
    """
    c = gf.Component("add_termination")
    comp = gf.get_component(component)
    term = gf.get_component(terminator)
    terminator_port_name = terminator_port_name or term.ports[0].name
    ref = c << comp
    names_to_terminate = port_names or [port.name for port in comp.ports]
    for port in comp.ports:
        if port.name in names_to_terminate:
            (c << term).connect(terminator_port_name, ref[port.name])
        else:
            c.add_port(port.name, port=ref[port.name])
    c.copy_child_info(comp)
    return c
