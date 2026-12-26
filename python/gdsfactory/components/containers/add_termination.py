import gdsfactory as gf
import gdsfactory.component_functions as cf
import gdsfactory.typings as gt
from gdsfactory.component_functions.tapers.taper import taper_terminator

__all__ = ["add_termination", "taper_terminator"]


@gf.cell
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
    return cf.add_termination(
        component=component,
        port_names=port_names,
        terminator=terminator,
        terminator_port_name=terminator_port_name,
    )
