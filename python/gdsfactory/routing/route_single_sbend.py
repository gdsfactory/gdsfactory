"""gdsfactory10's mirror of gdsfactory9's ``routing/route_single_sbend.py``."""

from __future__ import annotations

from typing import TYPE_CHECKING, Annotated, TypedDict, Unpack

from gdsfactory import _gdsf
from gdsfactory._migration import MirrorTypeDivergence, mirrors

if TYPE_CHECKING:
    import gdsfactory as gf
    import gdsfactory.typings as gt
    from gdsfactory._gdsf import Component
    from gdsfactory.component import Instance
    from gdsfactory.typings import ComponentSpec, CrossSectionSpec, Port


__all__ = ["add_straight", "route_bundle_sbend", "route_single_sbend"]


class _ConnectOptions(TypedDict, total=False):
    mirror: bool
    other_port_name: str | None
    allow_width_mismatch: bool | None
    allow_type_mismatch: bool | None
    allow_layer_mismatch: bool | None


def add_straight(
    component: _gdsf.Component,
    port: _gdsf.Port,
    length: float,
    port_index: int,
    cross_section: gt.CrossSectionSpec,
    width: float | None = None,
    **connect_kwargs: Unpack[_ConnectOptions],
) -> gf.Port:
    """Add a straight of `length` to a port and return its far port, as gdsfactory9's."""
    if not length:
        return port
    from gdsfactory._resolve import get_component

    straight = component << get_component(
        "straight", length=length, cross_section=cross_section, width=width
    )
    ports = list(straight.ports)
    straight.connect(ports[port_index], port, **connect_kwargs)
    return list(straight.ports)[1 - port_index]


@mirrors(
    "gdsfactory.routing.route_single_sbend.route_bundle_sbend",
    type_divergence={
        "return": "gdsfactory10 returns Instance instead of gdsfactory9's ComponentReference"
    },
)
def route_bundle_sbend(
    component: Component,
    port1: Port,
    port2: Port,
    bend_s: ComponentSpec = "bend_s",
    cross_section: CrossSectionSpec = "strip",
    allow_layer_mismatch: bool = False,
    allow_width_mismatch: bool = False,
    start_straight_length: float = 0.0,
    end_straight_length: float = 0.0,
) -> Annotated[
    Instance,
    MirrorTypeDivergence(
        "gdsfactory10 returns Instance instead of gdsfactory9's ComponentReference"
    ),
]:
    """Legacy · gdsfactory9. Connect two ports with an S-bend.

    For new routes, plan with `gf.plan` and call the materializer: `mat(c, spines)`.

    Re-modeled: `bend_s`/`straight` come from the project's store.

    Args:
        component: to add the route to.
        port1: start port.
        port2: end port.
        bend_s: Sbend component.
        cross_section: cross_section.
        allow_layer_mismatch: allow layer mismatch.
        allow_width_mismatch: allow width mismatch.
        start_straight_length: length of the straight at the start of the route.
        end_straight_length: length of the straight at the end of the route.

    Returns:
        [type_divergence: gdsfactory10 returns Instance instead of gdsfactory9's ComponentReference] Result of type `Instance`.

    Example:
        ```gdsf
        # Legacy · gdsfactory9
        import gdsfactory as gf

        c = gf.Component()
        s1 = c << gf.components.straight(length=5)
        s2 = c << gf.components.straight(length=5)
        s2.move((30, 10))
        gf.routing.route_bundle_sbend(c, [s1.ports["o2"]], [s2.ports["o1"]])
        c.plot()
        ```
    """
    from gdsfactory._resolve import get_component

    bend_port1 = add_straight(
        component,
        port1,
        start_straight_length,
        0,
        cross_section,
        allow_layer_mismatch=allow_layer_mismatch,
        allow_width_mismatch=allow_width_mismatch,
    )
    bend_port2 = add_straight(
        component,
        port2,
        end_straight_length,
        1,
        cross_section,
        allow_layer_mismatch=allow_layer_mismatch,
        allow_width_mismatch=allow_width_mismatch,
    )
    ysize = bend_port2.center[1] - bend_port1.center[1]
    xsize = bend_port2.center[0] - bend_port1.center[0]
    size = (xsize, ysize) if port1.orientation in [0, 180] else (ysize, -xsize)
    bend = get_component(bend_s, size=size, cross_section=cross_section)

    bend_ref = component << bend
    bend_ref.connect(
        list(bend_ref.ports)[0],
        bend_port1,
        allow_layer_mismatch=allow_layer_mismatch,
        allow_width_mismatch=allow_width_mismatch,
    )

    orthogonality_error = abs(abs(port1.orientation - port2.orientation) - 180)
    if orthogonality_error > 0.1:
        raise ValueError(
            f"Ports need to have orthogonal orientation {orthogonality_error}\n"
            f"port1 = {port1.orientation} deg and port2 = {port2.orientation}"
        )
    component.record_route_connect(list(bend_ref.ports)[1], bend_port2)
    return bend_ref


route_single_sbend = route_bundle_sbend
"""The single Sbend route, as gdsfactory's deprecated alias."""
