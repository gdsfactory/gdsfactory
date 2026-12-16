"""gdsfactory10's mirror of gdsfactory9's ``routing/sort_ports.py``."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

from gdsfactory import _gdsf
from gdsfactory._migration import mirrors

if TYPE_CHECKING:
    import gdsfactory as gf
    from gdsfactory.typings import Port, Ports


__all__ = ["get_port_x", "get_port_y", "sort_ports", "sort_ports_x", "sort_ports_y"]


@mirrors("gdsfactory.routing.sort_ports.get_port_x")
def get_port_x(port: Port) -> float:
    """A port's center x, as gdsfactory9's.

    Args:
        port: Port to inspect or transform.

    Returns:
        Computed floating-point value.

    Example:
        ```gdsf
        import gdsfactory as gf
        from gdsfactory.routing.sort_ports import get_port_x

        get_port_x(gf.components.straight(length=10).ports["o2"])
        ```
    """
    return port.center[0]


@mirrors("gdsfactory.routing.sort_ports.get_port_y")
def get_port_y(port: Port) -> float:
    """A port's center y, as gdsfactory9's.

    Args:
        port: Port to inspect or transform.

    Returns:
        Computed floating-point value.

    Example:
        ```gdsf
        import gdsfactory as gf
        from gdsfactory.routing.sort_ports import get_port_y

        get_port_y(gf.components.straight(length=10).ports["o2"])
        ```
    """
    return port.center[1]


@mirrors("gdsfactory.routing.sort_ports.sort_ports_x")
def sort_ports_x(ports: Ports) -> list[Port]:
    """Ports sorted west-to-east by center x, as gdsfactory9's.

    Args:
        ports: Ports to process.

    Returns:
        Result of type `list[Port]`.

    Example:
        ```gdsf
        import gdsfactory as gf
        from gdsfactory.routing.sort_ports import sort_ports_x

        [p.name for p in sort_ports_x(gf.components.mmi1x2().ports)]
        ```
    """
    return sorted(ports, key=get_port_x)


@mirrors("gdsfactory.routing.sort_ports.sort_ports_y")
def sort_ports_y(ports: Ports) -> list[Port]:
    """Ports sorted south-to-north by center y, as gdsfactory9's.

    Args:
        ports: Ports to process.

    Returns:
        Result of type `list[Port]`.

    Example:
        ```gdsf
        import gdsfactory as gf
        from gdsfactory.routing.sort_ports import sort_ports_y

        [p.name for p in sort_ports_y(gf.components.mmi1x2().ports)]
        ```
    """
    return sorted(ports, key=get_port_y)


def _sort(
    key_func: Callable[[gf.Port], float],
    ports1: list[_gdsf.Port],
    enforce_port_ordering: bool,
    ports2: list[_gdsf.Port],
) -> None:
    ports1.sort(key=key_func)
    if not enforce_port_ordering:
        ports2.sort(key=key_func)


@mirrors("gdsfactory.routing.sort_ports.sort_ports")
def sort_ports(
    ports1: Ports,
    ports2: Ports,
    enforce_port_ordering: bool,
) -> tuple[list[Port], list[Port]]:
    """Two sorted port lists, as `gf.routing.sort_ports.sort_ports`.

    With `enforce_port_ordering`, only `ports2` is reordered to match `ports1`;
    otherwise the two lists sort independently.

    Args:
        ports1: the starting ports.
        ports2: the ending ports.
        enforce_port_ordering: if True, only ports2 will be sorted in accordance with ports1. If False, the two lists will be sorted independently.

    Returns:
        Result of type `tuple[list[Port], list[Port]]`.

    Example:
        ```gdsf
        import gdsfactory as gf
        from gdsfactory.routing.sort_ports import sort_ports

        a = gf.components.mmi1x2()
        p1, p2 = sort_ports([a.ports["o3"], a.ports["o2"]], [a.ports["o2"], a.ports["o3"]], enforce_port_ordering=False)
        ([p.name for p in p1], [p.name for p in p2])
        ```
    """
    original_ports1 = list(ports1)
    ports1_list = list(ports1)
    ports2_list = list(ports2)

    if len(ports1_list) != len(ports2_list):
        raise ValueError(
            f"ports1={len(ports1_list)} and ports2={len(ports2_list)} must be equal"
        )
    if not ports1_list:
        raise ValueError("ports1 is an empty list")

    if ports1_list[0].orientation in (0, 180) and ports2_list[0].orientation in (
        0,
        180,
    ):
        _sort(get_port_y, ports1_list, enforce_port_ordering, ports2_list)
    elif ports1_list[0].orientation in (90, 270) and ports2_list[0].orientation in (
        90,
        270,
    ):
        _sort(get_port_x, ports1_list, enforce_port_ordering, ports2_list)
    else:
        axis = "X" if ports1_list[0].orientation in (0, 180) else "Y"
        key = get_port_y if axis == "X" else get_port_x
        ports1_list.sort(key=key)
        if not enforce_port_ordering:
            ports2_list.sort(key=key)

    if enforce_port_ordering:
        ports2_list = [ports2_list[original_ports1.index(p1)] for p1 in ports1_list]

    return ports1_list, ports2_list
