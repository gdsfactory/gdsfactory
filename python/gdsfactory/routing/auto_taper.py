"""gdsfactory10's mirror of gdsfactory9's ``routing/auto_taper.py``.

Automatic tapers between routing cross-sections. gdsfactory10 has no PDK layer-
transition registry or port `layer`/`port_type`, so a port with no
registered transition is returned unchanged; a registered taper is placed from
the project's store and its far port returned.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, TypedDict

from gdsfactory import _gdsf
from gdsfactory._migration import mirrors

if TYPE_CHECKING:
    from collections.abc import Iterable

    import gdsfactory as gf
    import gdsfactory.typings as gt
    from gdsfactory._gdsf import Component
    from gdsfactory.typings import CrossSectionSpec, LayerTransitions, Port, Ports


__all__ = ["add_auto_tapers", "auto_taper_to_cross_section"]


class _TaperOptions(TypedDict, total=False):
    width1: float
    width2: float
    cross_section: gt.CrossSectionSpec
    port_types: tuple[str, str]


def _taper_cell(
    port: _gdsf.Port,
    target_width: float,
    taper: gt.ComponentSpecOrComponent,
    reverse: bool,
    cross_section: gt.CrossSectionSpec | None = None,
) -> _gdsf.Component:
    """Build and validate the taper before mutating the destination.

    The taper sits on the route's own profile when one is given, so a width
    taper on a metal route lands on the metal layer rather than the generic
    one.
    """
    from gdsfactory._resolve import get_component

    width: _TaperOptions = (
        {"width2": port.width, "width1": target_width}
        if reverse
        else {"width1": port.width, "width2": target_width}
    )
    if cross_section is not None:
        width["cross_section"] = cross_section
    if taper == WIDTH_TAPER and getattr(port, "domain", None) == "electrical":
        width["port_types"] = ("electrical", "electrical")
    taper_component = get_component(taper, **width)
    ports = list(taper_component.ports)
    if len(ports) != 2:
        raise ValueError(
            f"Taper component should have two ports! Got {[p.name for p in ports]}."
        )
    return taper_component


def _attach(
    component: _gdsf.Component,
    port: _gdsf.Port,
    taper_component: _gdsf.Component | None,
) -> gf.Port:
    if taper_component is None:
        return port
    reference = component << taper_component
    reference.connect(taper_component.ports[0].name, port)
    return list(reference.ports)[1]


@mirrors("gdsfactory.routing.auto_taper.add_auto_tapers")
def add_auto_tapers(
    component: Component,
    ports: Ports,
    cross_section: CrossSectionSpec,
    layer_transitions: LayerTransitions | None = None,
) -> list[Port]:
    """Add tapers to the ports of a component, as gdsfactory9's.

    Re-modeled: a port whose **layer** differs from the route's takes a
    registered `layer_transitions` entry or is returned unchanged (gdsfactory10 has no
    PDK cross-layer transitions); a port on the route's own layer whose
    **width** differs takes the plain width taper gdsfactory9's generic PDK
    registers for its routing layers (`{"WG": taper, "M3": taper_electrical}`,
    both a length-10 `taper`), which is what a fanout to a wide pad needs.

    Args:
        component: the component to add tapers to.
        ports: the list of ports.
        cross_section: the cross section to route to.
        layer_transitions: the layer transitions dictionary to use (use the pdk default if None).

    Returns:
        The new list of ports, on the opposite end of the tapers.

    Example:
        ```gdsf
        import gdsfactory as gf
        from gdsfactory.routing.auto_taper import add_auto_tapers

        c = gf.Component()
        ref = c << gf.components.straight(length=10, width=1.0)
        ports = add_auto_tapers(c, list(ref.ports), gf.cross_section.strip(width=0.5))
        c.plot()
        ```
    """
    return [
        _attach(component, port, cell)
        for port, cell in _auto_taper_cells(ports, cross_section, layer_transitions)
    ]


def _auto_taper_cells(
    ports: Iterable[Port],
    cross_section: CrossSectionSpec,
    layer_transitions: LayerTransitions | None = None,
) -> list[tuple[Port, Component | None]]:
    from gdsfactory.pdk import get_active_pdk, get_cross_section

    cross_section = get_cross_section(cross_section)
    layer = cross_section.layer
    target_width = cross_section.width
    if layer_transitions is None:
        # The active PDK registers its width tapers per routing layer
        # (`{"WG": taper, "M3": taper_electrical}` for the generic PDK).
        layer_transitions = dict(get_active_pdk().layer_transitions or {})
    else:
        layer_transitions = dict(layer_transitions)
    result = []
    for port in ports:
        taper = layer_transitions.get(port.cross_section_name)
        if taper is None:
            same_layer = getattr(port, "layer", None) == layer
            width = getattr(port, "width", None)
            if (
                not same_layer
                or width is None
                or abs(float(width) - float(target_width)) < 1e-9
            ):
                result.append((port, None))
                continue
            taper = layer_transitions.get(layer, WIDTH_TAPER)
        reverse = bool(getattr(taper, "reverse", False))
        taper_name = taper if isinstance(taper, str) else getattr(taper, "name", taper)
        result.append(
            (port, _taper_cell(port, target_width, taper_name, reverse, cross_section))
        )
    return result


WIDTH_TAPER = "taper"
"""The width taper gdsfactory's generic PDK registers per routing layer."""


@mirrors("gdsfactory.routing.auto_taper.auto_taper_to_cross_section")
def auto_taper_to_cross_section(
    component: Component,
    port: Port,
    cross_section: CrossSectionSpec,
    layer_transitions: LayerTransitions | None = None,
) -> Port:
    """Taper a port to a cross-section, as gdsfactory9's.

    Re-modeled: a port with no registered transition is returned unchanged.

    Args:
        component: the component to place into.
        port: a port to connect to, usually from a ComponentReference.
        cross_section: a cross section to transition to.
        layer_transitions: the layer transitions dictionary to use (use the pdk default if None).

    Returns:
        The port at the opposite (unconnected end) of the taper.

    Example:
        ```gdsf
        import gdsfactory as gf
        from gdsfactory.routing.auto_taper import auto_taper_to_cross_section

        c = gf.Component()
        ref = c << gf.components.straight(length=10, width=1.0)
        p = auto_taper_to_cross_section(c, ref.ports["o2"], gf.cross_section.strip(width=0.5))
        round(p.width, 3)
        ```
    """
    from gdsfactory.pdk import get_cross_section

    cross_section = get_cross_section(cross_section)
    target_width = cross_section.width
    layer_transitions = layer_transitions or {}
    taper = layer_transitions.get(port.cross_section_name)
    if taper is None:
        return port
    reverse = bool(getattr(taper, "reverse", False))
    taper_name = taper if isinstance(taper, str) else getattr(taper, "name", taper)
    # A generic width taper needs the target stack, not its default strip.
    # A custom transition may only accept the two widths.
    profile = cross_section if taper_name == WIDTH_TAPER else None
    return _attach(
        component, port, _taper_cell(port, target_width, taper_name, reverse, profile)
    )
