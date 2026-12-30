"""containers.blackbox: an outline that keeps a component's external interface."""

import gdsfactory as gf
import gdsfactory.typings as gt

__all__ = ["blackbox"]


def blackbox(
    component: gt.ComponentSpecOrComponent = "mmi1x2",
    layer: gt.LayerSpec = "FLOORPLAN",
) -> gf.Component:
    """Returns an outline of a component that keeps its ports and pins.

    Args:
        component: component to outline.
        layer: layer of the rectangle that replaces the geometry.

    Notes:
        One rectangle on `layer` covers `component`'s bounding box. Each port
        keeps its name, position, orientation, cross-section, type and `info`, and
        each pin its name and ports. The polygons, labels, child cells, nets,
        settings and `info` of `component` are left out.
    """
    component = gf.get_component(component)
    (xmin, ymin), (xmax, ymax) = component.bounds()
    if xmin >= xmax or ymin >= ymax:
        raise ValueError(
            f"blackbox: {component.name!r} has no area to outline, its bounding box "
            f"is {((xmin, ymin), (xmax, ymax))}"
        )

    c = gf.Component("blackbox")
    c.add_rectangle(layer, xmin, ymin, xmax, ymax)
    c.add_ports(component.ports)
    for pin in component.pins:
        c.add_pin(pin.name, [port.name for port in pin.ports])
    return c
