"""containers.add_trenches: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import gdsfactory as gf
import gdsfactory.typings as gt
from gdsfactory.component_functions.layers import get_layer

__all__ = ["add_trenches", "add_trenches90"]


def add_trenches(
    component: gt.ComponentSpecOrComponent = "coupler",
    layer_component: gt.LayerSpec = "WG",
    layer_trench: gt.LayerSpec = "DEEP_ETCH",
    width_trench: float = 2.0,
    cross_section: gf.cross_section.CrossSectionSpec | None = None,
    top: float | None = None,
    bot: float | None = None,
    right: float | None = 0.0,
    left: float | None = 0.0,
    *,
    bbox: gt.ComponentSpecOrComponent,
) -> gf.Component:
    """Return inverted component with trenches.

    Args:
        component: component to add to the trenches.
        layer_component: layer of the component to invert.
        layer_trench: layer of the trenches.
        width_trench: width of the trenches.
        cross_section: spec (CrossSection, string or dict).
        top: width of the trench on the top. If None uses width_trench.
        bot: width of the trench on the bottom. If None uses width_trench.
        right: width of the trench on the right. If None uses width_trench.
        left: width of the trench on the left. If None uses width_trench.

    Notes:
        `component` inverted: a `bbox` grown by the trench widths on
        `layer_trench` minus the component on `layer_component`. gdsfactory9's
        component default is `coupler`; here it is a component-reference
        parameter, flattened before the boolean. A side of None means
        `width_trench`. `cross_section` is accepted and **deprecated**: gdsfactory9
        uses it only for `cross_section.add_bbox(c)` (a slab rectangle around the
        cell), which gdsfactory10 does not model — a profile's slab is a swept section
        (the divergence record).
    """
    if cross_section is not None:
        import warnings

        from gdsfactory._migration import GdsfDeprecationWarning

        warnings.warn(
            "cross_section is deprecated on add_trenches: gdsfactory10 models a profile's slab as a swept section and draws no bbox rectangle",
            GdsfDeprecationWarning,
            stacklevel=2,
        )
    top = width_trench if top is None else top
    bot = width_trench if bot is None else bot
    right = width_trench if right is None else right
    left = width_trench if left is None else left

    core = gf.get_component(component).copy()
    core.flatten()
    clad = gf.get_cell(bbox)(
        component=core, layer=layer_trench, top=top, bottom=bot, left=left, right=right
    )
    result = gf.boolean(
        clad,
        core,
        operation="not",
        layer1=get_layer(layer_trench),
        layer2=get_layer(layer_component),
        layer=get_layer(layer_trench),
    )
    result.add_ports(core.ports)
    return result


def add_trenches90(
    *,
    add_trenches: gt.ComponentSpecOrComponent,
    bend_euler: gt.ComponentSpecOrComponent,
) -> gf.Component:
    """`add_trenches` on a `bend_euler` with no trench top or left and a full
    right trench (gdsfactory9's alias).

    Args:
    """
    c = gf.Component("add_trenches90")
    c.add_ports(
        (
            c
            << gf.get_cell(add_trenches)(
                component=gf.get_cell(bend_euler)(), top=0.0, left=0.0, right=2.0
            )
        ).ports
    )
    # gdsfactory flattens here, so the netlist records no instances.
    c.flatten()
    return c
