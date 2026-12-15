import gdsfactory as gf
from gdsfactory.component_functions._geometry import add_clockwise
from gdsfactory.component_functions.containers._helpers import _as_component
from gdsfactory.component_functions.mmis.mmi1x2 import mmi1x2
from gdsfactory.component_functions.waveguides.straight import straight
import gdsfactory.component_functions as cf


@gf.cell
def extend_ports_list(
    component_spec="mmi1x2",
    extension="straight",
    extension_port_name="",
    ignore_ports=(),
):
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
