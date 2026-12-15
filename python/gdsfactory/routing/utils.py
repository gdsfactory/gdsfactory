"""gdsfactory10's mirror of gdsfactory9's ``routing/utils.py``."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from typing import Sequence

    from gdsfactory._gdsf import CrossSection
    from gdsfactory.typings import ComponentSpec, Port


from gdsfactory._migration import mirrors

__all__ = [
    "BendPortTypeError",
    "RouteWarning",
    "check_ports_have_equal_spacing",
    "direction_ports_from_list_ports",
    "get_default_bend",
    "get_list_ports_angle",
    "validate_bend90",
]


class BendPortTypeError(ValueError):
    """Raised when a bend cannot be placed on a route (gdsfactory9's)."""


class RouteWarning(UserWarning):
    """A routing warning (gdsfactory9's ``RouteWarning``)."""


@mirrors("gdsfactory.routing.utils.check_ports_have_equal_spacing")
def check_ports_have_equal_spacing(list_ports: Sequence[Port]) -> float:
    """The port separation, raising unless it is constant, as gdsfactory9's.

    Args:
        list_ports: List ports.

    Returns:
        Computed floating-point value.

    Example:
        ```gdsf
        import gdsfactory as gf
        from gdsfactory.port import port_array
        from gdsfactory.routing.utils import check_ports_have_equal_spacing

        ports = port_array(n=3, pitch=(0.0, 5.0), cross_section=gf.cross_section.strip())
        check_ports_have_equal_spacing(ports)
        ```
    """
    if not isinstance(list_ports, list):
        raise ValueError(f"list_ports should be a list of ports, got {list_ports}")
    if not list_ports:
        raise ValueError("list_ports should not be empty")

    orientation = get_list_ports_angle(list_ports)
    if orientation in (0, 180):
        xys = [port.y for port in list_ports]
    else:
        xys = [port.x for port in list_ports]

    seps = [round(abs(c2 - c1), 5) for c1, c2 in zip(xys[1:], xys[:-1])]
    different = set(seps)
    if len(different) > 1:
        raise ValueError(f"Ports should have the same separation. Got {different}")
    return float(seps[0])


@mirrors("gdsfactory.routing.utils.direction_ports_from_list_ports")
def direction_ports_from_list_ports(
    optical_ports: Sequence[Port],
) -> dict[str, list[Port]]:
    """Ports grouped E/N/W/S, each sorted like gdsfactory9's.

    Args:
        optical_ports: Optical ports.

    Returns:
        Result of type `dict[str, list[Port]]`.

    Example:
        ```gdsf
        import gdsfactory as gf
        from gdsfactory.routing.utils import direction_ports_from_list_ports

        grouped = direction_ports_from_list_ports(list(gf.components.mmi1x2().ports))
        {k: [p.name for p in v] for k, v in grouped.items() if v}
        ```
    """
    direction_ports = {"E": [], "N": [], "W": [], "S": []}
    for port in optical_ports:
        orientation = (port.orientation + 360.0) % 360
        if orientation <= 45.0 or orientation >= 315:
            direction_ports["E"].append(port)
        elif orientation <= 135.0:
            direction_ports["N"].append(port)
        elif orientation <= 225.0:
            direction_ports["W"].append(port)
        else:
            direction_ports["S"].append(port)

    for direction, ports in direction_ports.items():
        if direction in ("E", "W"):
            ports.sort(key=lambda port: port.y)
        if direction in ("S", "N"):
            ports.sort(key=lambda port: port.x)
    return direction_ports


@mirrors("gdsfactory.routing.utils.get_default_bend")
def get_default_bend(port_type: str, cross_section: CrossSection) -> str:
    """The default bend for a Manhattan route, as gdsfactory9's.

    Re-modeled: the caller passes the cross-section's `domain`; an electrical route gets a square corner, a multi-band
    cross-section the sections corner.

    Args:
        port_type: Port type string.
        cross_section: Cross-section specification.

    Returns:
        Formatted string result.

    Example:
        ```gdsf
        import gdsfactory as gf
        from gdsfactory.routing.utils import get_default_bend

        get_default_bend("optical", gf.cross_section.strip())
        ```
    """
    if port_type != "electrical":
        return "bend_euler"
    return "wire_corner_sections" if len(cross_section.bands()) > 1 else "wire_corner"


@mirrors("gdsfactory.routing.utils.get_list_ports_angle")
def get_list_ports_angle(list_ports: Sequence[Port]) -> float | None:
    """The shared orientation of a list of ports, as gdsfactory9's.

    Args:
        list_ports: List ports.

    Returns:
        Result of type `float | None`.

    Example:
        ```gdsf
        import gdsfactory as gf
        from gdsfactory.routing.utils import get_list_ports_angle

        a = gf.components.mmi1x2()
        get_list_ports_angle([a.ports["o2"], a.ports["o3"]])
        ```
    """
    if not list_ports:
        return None
    if len({port.orientation for port in list_ports}) > 1:
        raise ValueError(f"All port angles should be the same. Got {list_ports}")
    return list_ports[0].orientation


@mirrors("gdsfactory.routing.utils.validate_bend90")
def validate_bend90(
    bend90: ComponentSpec,
    port_type: str,
    default_bend: str,
) -> None:
    """Raise unless a bend can be placed on a route, as gdsfactory9's.

    A bend must have exactly two ports carrying `port_type`, a domain or a
    legacy type (an unspecified port, or an unspecified `port_type`, matches
    any); the error suggests a different bend unless the caller already
    asked for the default one (the `function_name` is the leaf the
    name is compared by).

    Args:
        bend90: Bend90.
        port_type: Port type string.
        default_bend: Default bend.

    Returns:
        None.

    Example:
        ```gdsf
        import gdsfactory as gf
        from gdsfactory.routing.utils import validate_bend90

        validate_bend90(gf.components.bend_euler(), "optical", "bend_euler")
        ```
    """
    ports = list(bend90.ports)
    hint = (
        ""
        if getattr(bend90, "function_name", None) == default_bend
        else f" Use bend={default_bend!r}."
    )
    if port_type not in (None, "unspecified"):
        matching = [
            p
            for p in ports
            if p.port_type == port_type or p.domain in ("unspecified", port_type)
        ]
        if not matching:
            raise BendPortTypeError(
                f"{len(matching)} {port_type!r} ports. "
                f"{[p.port_type for p in ports]}{hint}"
            )
    if len(ports) == 2:
        return
    raise BendPortTypeError(
        f"Bend {bend90.name!r} has {len(ports)} ports, but needs 2 to route.{hint}"
    )
