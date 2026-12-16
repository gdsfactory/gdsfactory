"""containers.extend_ports_list: gdsfactory-compatible cells rebuilt with gdsfactory10."""

from collections.abc import Sequence

import gdsfactory as gf
import gdsfactory.typings as gt
from gdsfactory.component_functions._geometry import add_clockwise
from gdsfactory.component_functions.containers._helpers import _as_component

__all__ = ["extend_ports_list"]


def extend_ports_list(
    component_spec: gt.ComponentSpecOrComponent = "mmi1x2",
    extension: gt.ComponentSpecOrComponent = "straight",
    extension_port_name: str | None = "",
    ignore_ports: Sequence[str] = (),
) -> gf.Component:
    """Returns a component with an extension attached to a list of ports.

    Args:
        component_spec: component from which to get ports.
        extension: function for extension.
        extension_port_name: to connect extension.
        ignore_ports: list of port names to ignore.

    Notes:
        A copy of `extension` on each port of `component_spec`, its
        `extension_port_name` (the first port) connected to the port. Every port of
        each copy except `ignore_ports` is promoted, named in gdsfactory9's
        `auto_rename_ports` order. gdsfactory9 takes the two components as specs;
        here they are component-reference parameters.
    """

    extension = gf.get_component(extension)

    component_spec = gf.get_component(component_spec)

    c = gf.Component("extend_ports_list")
    extension_component = _as_component(extension)
    port_name = extension_port_name or extension_component.ports[0].name
    added = []
    for port in _as_component(component_spec).ports:
        ref = c << extension_component
        ref.connect(port_name, port)
        added += [ext for ext in ref.ports if ext.name not in ignore_ports]
    add_clockwise(c, added)
    return c
