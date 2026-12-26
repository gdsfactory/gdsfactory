"""gdsfactory10's mirror of gdsfactory9's ``routing/route_bundle_sbend.py``.

Places sbend routes between two bundles. gdsfactory10 re-models the return: the
kfactory `ManhattanRoute` list becomes the placed references, and the
auto-taper step is skipped (gdsfactory10 has no PDK layer transitions).

`enforce_port_ordering` defaults to False (gdsfactory9's is True): both lists
are sorted along the axis across the ports, so the n-th start port joins the
n-th end port and the S-bends do not cross whatever order the ports arrive in.
Passing `enforce_port_ordering=True` keeps the caller's pairing.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from gdsfactory import _gdsf

if TYPE_CHECKING:
    import gdsfactory as gf
    import gdsfactory.typings as gt


__all__ = ["route_bundle_sbend"]


def route_bundle_sbend(
    component: _gdsf.Component,
    ports1: list[_gdsf.Port] | _gdsf.Port,
    ports2: list[_gdsf.Port] | _gdsf.Port,
    bend_s: gt.ComponentSpecOrComponent = "bend_s",
    sort_ports: bool = True,
    enforce_port_ordering: bool = False,
    allow_width_mismatch: bool | None = None,
    allow_layer_mismatch: bool | None = None,
    allow_type_mismatch: bool | None = None,
    port_name: str = "o1",
    use_port_width: bool = True,
    auto_taper: bool = True,
    cross_section: gt.CrossSectionSpec | None = None,
    layer_transitions: gt.LayerTransitions | None = None,
    start_straight_length: float = 0.0,
    end_straight_length: float = 0.0,
    **kwargs: object,
) -> list[gf.Instance]:
    """Legacy · gdsfactory9. Connect two port bundles with S-bends.

    For new routes, plan with `gf.plan` and call the materializer: `mat(c, spines)`.

    Re-modeled: returns the placed sbend references (gdsfactory10 has no kfactory
    route type); `p1.info["cross_section"]` is replaced by the `cross_section`
    argument, and `auto_taper`/`layer_transitions` are not honored.

    With `sort_ports` (the default) and `enforce_port_ordering=False` (gdsfactory10's
    default), both lists are sorted along the axis across the ports, so the
    S-bends pair in order and never cross; `enforce_port_ordering=True` keeps
    the caller's pairing and only reorders `ports2` to follow `ports1`.
    """
    from gdsfactory._resolve import get_component
    from gdsfactory.routing.route_single_sbend import add_straight
    from gdsfactory.routing.sort_ports import sort_ports as sort_ports_function

    if not isinstance(ports1, (list, tuple)):
        ports1 = [ports1]
    if not isinstance(ports2, (list, tuple)):
        ports2 = [ports2]
    if sort_ports:
        ports1, ports2 = sort_ports_function(
            ports1, ports2, enforce_port_ordering=enforce_port_ordering
        )

    references = []
    for p1, p2 in zip(list(ports1), list(ports2)):
        orthogonality_error = abs(abs(p1.orientation - p2.orientation) - 180)
        if orthogonality_error > 0.1:
            raise ValueError(
                f"Ports need to have orthogonal orientation {orthogonality_error}\n"
                f"port1 = {p1.orientation} deg and port2 = {p2.orientation}"
            )
        straight_cross_section = cross_section or "strip"
        bend_width = p1.width if use_port_width else None
        bend_port1 = add_straight(
            component,
            p1,
            start_straight_length,
            0,
            straight_cross_section,
            width=bend_width,
            allow_width_mismatch=allow_width_mismatch,
            allow_layer_mismatch=allow_layer_mismatch,
            allow_type_mismatch=allow_type_mismatch,
        )
        bend_port2 = add_straight(
            component,
            p2,
            end_straight_length,
            1,
            straight_cross_section,
            width=bend_width,
            allow_width_mismatch=allow_width_mismatch,
            allow_layer_mismatch=allow_layer_mismatch,
            allow_type_mismatch=allow_type_mismatch,
        )
        xs = bend_port2.center[0] - bend_port1.center[0]
        ys = bend_port2.center[1] - bend_port1.center[1]
        if p1.orientation in (0, 180):
            xsize, ysize = xs, ys
        elif p1.orientation == 90:
            xsize, ysize = ys, -xs
        else:
            xsize, ysize = -ys, xs

        from gdsfactory._resolve import _overrides

        bend_kwargs = dict(kwargs)
        settings = _overrides(bend_kwargs)
        if cross_section is not None:
            bend_kwargs["cross_section"] = cross_section
        if use_port_width:
            bend = get_component(
                bend_s,
                size=(xsize, ysize),
                width=p1.width,
                settings=settings,
                **bend_kwargs,
            )
        else:
            bend = get_component(
                bend_s, size=(xsize, ysize), settings=settings, **bend_kwargs
            )
        sbend = component << bend
        sbend.connect(
            port_name,
            bend_port1,
            allow_width_mismatch=allow_width_mismatch,
            allow_layer_mismatch=allow_layer_mismatch,
            allow_type_mismatch=allow_type_mismatch,
        )
        far_port = next((port for port in sbend.ports if port.name != port_name), None)
        if far_port is not None:
            component.record_route_connect(far_port, bend_port2)
        references.append(sbend)
    return references
