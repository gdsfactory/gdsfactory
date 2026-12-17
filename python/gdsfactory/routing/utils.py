"""gdsfactory10's mirror of gdsfactory9's ``routing/utils.py``."""

from __future__ import annotations

import contextvars
from typing import TYPE_CHECKING, Annotated, cast

if TYPE_CHECKING:
    from typing import Sequence

    from gdsfactory._gdsf import CrossSection
    from gdsfactory.typings import ComponentSpec, ComponentSpecOrComponent, Port


from gdsfactory._migration import MirrorTypeDivergence, mirrors

__all__ = [
    "BendPortTypeError",
    "RouteWarning",
    "check_ports_have_equal_spacing",
    "direction_ports_from_list_ports",
    "get_default_bend",
    "get_list_ports_angle",
    "set_default_bend",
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


#: The bends a script declared, by port domain, as an immutable set of pairs so a
#: context never sees a dict mutated by another one. A project's package
#: declaration (`gdsfactory._context.declared_bend`) answers first; this is the
#: fallback below it.
_DEFAULT_BENDS: contextvars.ContextVar[
    tuple[tuple[str, ComponentSpecOrComponent], ...]
] = contextvars.ContextVar("gdsf_default_bends", default=())


def set_default_bend(
    bend: ComponentSpecOrComponent | None, *, domain: str = "optical"
) -> None:
    """Declare the bend routers place for `domain` in this context, when none is named.

    A **fallback below the project's declaration**: a PDK states the bend it
    routes with once, in its package's `DEFAULT_BEND` (read by
    `gdsfactory._context.declared_bend`), and that value wins. This setter is for
    a script or a host that wants to override it for its own calls. A value may
    be a cell factory, a cell name or spec, or a built `Component` - a router
    reads only its two ports.

    `route_single`, `route_bundle`, `route_south`, `route_fiber_array`,
    `add_fiber_array` and `add_fiber_single` all ask `get_default_bend`, so one
    call reaches every one of them. Domains are independent, so declaring an
    optical bend leaves an electrical route's wire corner alone. `bend=None`
    clears the declaration, and a name under `domain="unspecified"` is the
    fallback for a domain that declares none. An explicit `bend=` at a call site
    still wins.

    !!! note "Per thread and per context"
        The declaration lives in a `ContextVar`, so it is visible to the
        context that set it and to contexts derived from it - not to a thread
        started afterwards: a `threading.Thread` or a `ThreadPoolExecutor`
        worker begins with an empty context (CPython's free-threaded 3.14 build
        is the exception), and its builds fall back to the rule. A PDK that
        builds on worker threads declares `DEFAULT_BEND` in its package
        instead.

    Args:
        bend: the bend to use for `domain`, or `None` to clear it.
        domain: the port domain this applies to: `"optical"` (default),
            `"electrical"`, or `"unspecified"` for any undeclared domain.

    Example:
        ```gdsf
        import gdsfactory as gf
        from gdsfactory.routing.utils import set_default_bend

        set_default_bend("bend_circular")            # every optical route
        set_default_bend("wire_corner", domain="electrical")
        set_default_bend(None)                       # back to the rule
        ```
    """
    declared = dict(_DEFAULT_BENDS.get())
    if bend is None:
        declared.pop(domain, None)
    else:
        declared[domain] = bend
    _DEFAULT_BENDS.set(tuple(declared.items()))


def _declared_for(port_type: str | None) -> ComponentSpecOrComponent | None:
    """The bend the build's project declares, for a route whose domain it covers.

    `DEFAULT_BEND` takes the place of the Euler bend gdsfactory places: an
    electrical route keeps its profile's wire corner, which a project overrides
    per domain with `set_default_bend(..., domain="electrical")`.
    """
    if port_type == "electrical":
        return None
    from gdsfactory import _context

    return cast("ComponentSpecOrComponent", _context.declared_bend())


@mirrors(
    "gdsfactory.routing.utils.get_default_bend",
    type_divergence={
        "return": "gdsfactory10 returns the bend itself (a cell factory, a name, a spec or a built cell) instead of a name"
    },
)
def get_default_bend(
    port_type: str | None, cross_section: CrossSection | None
) -> Annotated[
    ComponentSpecOrComponent,
    MirrorTypeDivergence(
        "gdsfactory10 returns the bend itself (a cell factory, a name, a spec or a built cell) instead of a name"
    ),
]:
    """The bend a router places when the caller names none, as gdsfactory9's.

    The project's `DEFAULT_BEND` declaration first, which lives in its package
    and belongs to the build's project and flavor rather than to a context a
    thread had to inherit; then what `set_default_bend` declared for the port's
    domain, then for `"unspecified"`; otherwise gdsfactory9's rule - an Euler
    bend for anything but an electrical profile, a wire corner for an electrical
    one. The value may be a cell factory, a cell name or spec, or a built
    `Component`: a router reads only its two ports.

    Args:
        port_type: Port type string, or `None` when the route has no profile.
        cross_section: Cross-section specification, or `None` when there is none
            to inspect (the rule then needs only the domain).

    Returns:
        The bend: a cell factory, a name or spec, or a built `Component`.

    Example:
        ```gdsf
        import gdsfactory as gf
        from gdsfactory.routing.utils import get_default_bend

        get_default_bend("optical", gf.cross_section.strip())
        ```
    """
    declared_by_project = _declared_for(port_type)
    if declared_by_project is not None:
        return declared_by_project
    declared = dict(_DEFAULT_BENDS.get())
    for key in (port_type, "unspecified"):
        if key is not None and key in declared:
            return declared[key]
    if cross_section is None:
        return "wire_corner" if port_type == "electrical" else "bend_euler"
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
    asked for the default one (compared by `function_name`, the leaf a name is
    compared by, or - for a fixed cell, which has no factory name - by the
    cell's own name).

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
        or getattr(bend90, "name", None) == default_bend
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
