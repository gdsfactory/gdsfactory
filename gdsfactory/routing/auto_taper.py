"""This module contains functions to automatically add tapers to a component's ports, and to create tapers between different cross sections."""

from __future__ import annotations

import warnings
from typing import cast

import gdsfactory as gf
from gdsfactory import LayerEnum
from gdsfactory.component import Component
from gdsfactory.port import Port
from gdsfactory.typings import CrossSectionSpec, LayerSpec, LayerTransitions, Ports


def _normalize_layer_transitions(
    layer_transitions: LayerTransitions,
) -> LayerTransitions:
    normalized: LayerTransitions = {}
    for key, value in layer_transitions.items():
        normalized_key: LayerSpec | tuple[LayerEnum | int, LayerEnum | int]
        if isinstance(key, tuple) and len(key) == 2:
            if all(isinstance(k, LayerEnum) for k in key):
                normalized_key = gf.get_layer(key[0]), gf.get_layer(key[1])
            else:
                normalized_key = gf.get_layer(cast("LayerSpec", key))
        else:
            normalized_key = gf.get_layer(cast("LayerSpec", key))
        normalized[normalized_key] = value
    return normalized


def _plan_auto_taper(
    p: Port,
    cs_layer: LayerEnum | int,
    cs_width: float,
    layer_transitions: LayerTransitions,
    warn: bool = True,
) -> tuple[Component, str, str] | None:
    """Returns (taper, port_name_at_p, port_name_to_route) or None if p needs no taper."""
    port_layer = gf.get_layer(p.layer)
    port_width = p.width
    reverse = False

    if port_layer != cs_layer:
        try:
            taper = layer_transitions.get((port_layer, cs_layer))
            if taper is None:
                taper = layer_transitions[cs_layer, port_layer]
                reverse = True
        except KeyError as e:
            raise KeyError(
                f"No registered tapers between routing layers {gf.get_layer_name(port_layer)!r} and {gf.get_layer_name(cs_layer)!r}!"
            ) from e
    elif p.iwidth != p.kcl.to_dbu(cs_width):
        try:
            taper = layer_transitions[port_layer]
        except KeyError:
            if warn:
                warnings.warn(
                    f"No registered width taper for layer {port_layer}. Skipping.",
                    stacklevel=5,
                )
            return None
    else:
        return None

    if reverse:
        taper_component = gf.get_component(taper, width2=port_width, width1=cs_width)
    else:
        taper_component = gf.get_component(taper, width1=port_width, width2=cs_width)

    # Ensure we filter out i.e. extra electrical ports if we should be looking at optical ones
    taper_ports = [tp for tp in taper_component.ports if tp.port_type == p.port_type]

    if len(taper_ports) != 2:
        raise ValueError(
            f"Taper component should have two ports of port_type={p.port_type!r}! Got {taper_component.ports}."
        )
    if taper_ports[0].layer == p.layer and taper_ports[0].width == p.width:
        p0, p1 = taper_ports
    elif taper_ports[1].layer == p.layer and taper_ports[1].width == p.width:
        p1, p0 = taper_ports
    else:
        width = p.width
        layer = gf.get_layer_info(p.layer)
        raise ValueError(
            f"Taper component ports do not match the port's layer and width!\nTaper name: {taper_component.name}\nPorts: {taper_ports}\nCross-section: {layer=}, {width=}"
        )
    assert p0.name is not None
    assert p1.name is not None
    return taper_component, p0.name, p1.name


def _get_layer_transitions(
    layer_transitions: LayerTransitions | None,
) -> LayerTransitions:
    if layer_transitions is None:
        pdk = gf.get_active_pdk()
        layer_transitions = pdk.layer_transitions
    return _normalize_layer_transitions(layer_transitions)


def add_auto_tapers(
    component: Component,
    ports: Ports,
    cross_section: CrossSectionSpec,
    layer_transitions: LayerTransitions | None = None,
) -> list[Port]:
    """Adds tapers to the ports of a component (to be used for routing) and returns the new lists of ports.

    Args:
        component: the component to add tapers to
        ports: the list of ports
        cross_section: the cross section to route to
        layer_transitions: the layer transitions dictionary to use (use the pdk default if None)

    Returns:
        The new list of ports, on the opposite end of the tapers
    """
    cross_section = gf.get_cross_section(cross_section)
    cs_layer = gf.get_layer(cross_section.layer)
    cs_width = cross_section.width
    layer_transitions = _get_layer_transitions(layer_transitions)

    # (port, None) for ports kept as-is
    # (port, (taper, p0, p1)) for ports to taper
    plan = [
        (p, _plan_auto_taper(p, cs_layer, cs_width, layer_transitions)) for p in ports
    ]

    result: list[Port] = []
    for p, taper_plan in plan:
        if taper_plan is None:
            result.append(p)
            continue
        taper_component, p0_name, p1_name = taper_plan
        taper_ref = component.add_ref(taper_component)
        taper_ref.connect(p0_name, p)
        port_new = taper_ref.ports[p1_name].copy()
        port_new.name = p.name
        result.append(port_new)
    return result


def get_auto_taper_length(
    port: Port,
    cross_section: CrossSectionSpec,
    layer_transitions: LayerTransitions | None = None,
) -> float:
    """Returns the length in um of the taper that add_auto_tapers adds at port.

    Returns 0 if the port needs no taper. Places nothing.

    Args:
        port: the port to taper.
        cross_section: the cross section to route to.
        layer_transitions: the layer transitions dictionary to use (use the pdk default if None)
    """
    cross_section = gf.get_cross_section(cross_section)
    taper_plan = _plan_auto_taper(
        port,
        gf.get_layer(cross_section.layer),
        cross_section.width,
        _get_layer_transitions(layer_transitions),
        warn=False,
    )
    if taper_plan is None:
        return 0.0
    taper_component, p0_name, p1_name = taper_plan
    p0 = taper_component.ports[p0_name]
    p1 = taper_component.ports[p1_name]
    return float(((p1.x - p0.x) ** 2 + (p1.y - p0.y) ** 2) ** 0.5)


def auto_taper_to_cross_section(
    component: gf.Component,
    port: Port,
    cross_section: CrossSectionSpec,
    layer_transitions: LayerTransitions | None = None,
) -> Port:
    """Creates a taper from a port to a given cross section and places it in the component. The opposite port of the taper will be returned.

    Args:
        component: the component to place into
        port: a port to connect to, usually from a ComponentReference
        cross_section: a cross section to transition to
        layer_transitions: the layer transitions dictionary to use (use the pdk default if None)

    Returns:
        The port at the opposite (unconnected end) of the taper.
    """
    # Reuse fast version above for legacy compatibility
    # (not used in new add_auto_tapers flow)
    cross_section = gf.get_cross_section(cross_section)
    cs_layer = gf.get_layer(cross_section.layer)
    cs_width = cross_section.width

    if layer_transitions is None:
        pdk = gf.get_active_pdk()
        layer_transitions = pdk.layer_transitions
    layer_transitions = _normalize_layer_transitions(layer_transitions)

    port_layer = gf.get_layer(port.layer)
    port_width = port.width
    reverse = False

    if port_layer != cs_layer:
        try:
            taper = layer_transitions.get((port_layer, cs_layer))
            if taper is None:
                taper = layer_transitions[cs_layer, port_layer]
                reverse = True
        except KeyError as e:
            raise KeyError(
                f"No registered tapers between routing layers {gf.get_layer_name(port_layer)!r} and {gf.get_layer_name(cs_layer)!r}!"
            ) from e
    elif port_width != cs_width:
        try:
            taper = layer_transitions[port_layer]
        except KeyError:
            warnings.warn(
                f"No registered width taper for layer {port_layer}. Skipping.",
                stacklevel=4,
            )
            return port
    else:
        return port
    if reverse:
        taper_component = gf.get_component(taper, width2=port_width, width1=cs_width)
    else:
        taper_component = gf.get_component(taper, width1=port_width, width2=cs_width)

    # ensure we filter out i.e. extra electrical ports if we should be looking at optical ones
    taper_ports = [p for p in taper_component.ports if p.port_type == port.port_type]

    if len(taper_ports) != 2:
        raise ValueError(
            f"Taper component should have two ports of port_type={port.port_type!r}! Got {taper_component.ports}."
        )
    if taper_ports[0].layer == port.layer and taper_ports[0].width == port.width:
        p0, p1 = taper_ports
    elif taper_ports[1].layer == port.layer and taper_ports[1].width == port.width:
        p1, p0 = taper_ports
    else:
        width = port.width
        layer = port.layer
        raise ValueError(
            f"Taper component ports do not match the port's layer and width!\nTaper name: {taper_component.name}\nPorts: {taper_ports}\nCross-section: {layer=}, {width=}"
        )
    taper_ref = component.add_ref(taper_component)
    assert p0.name is not None
    taper_ref.connect(p0.name, port)
    port_new = taper_ref.ports[p1.name].copy()
    port_new.name = port.name
    return port_new
