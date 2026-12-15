from collections.abc import Sequence

import gdsfactory as gf
import gdsfactory.component_functions as cf
import gdsfactory.typings as gt

__all__ = ["extend_ports_list"]


@gf.cell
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
    return cf.extend_ports_list(
        component_spec=component_spec,
        extension=extension,
        extension_port_name=extension_port_name,
        ignore_ports=ignore_ports,
    )
