import gdsfactory as gf
from gdsfactory.component_functions.bends.bend_euler import bend_euler
from gdsfactory.component_functions.couplers.coupler import coupler
from gdsfactory.component_functions.layers import get_layer
from gdsfactory.component_functions.shapes.bbox import bbox
import gdsfactory.component_functions as cf


@gf.cell
def add_trenches(
    component="coupler",
    layer_component="WG",
    layer_trench="DEEP_ETCH",
    width_trench=2.0,
    cross_section: gf.cross_section.CrossSectionSpec = None,
    top=None,
    bot=None,
    right=0.0,
    left=0.0,
):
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
        parameter, flattened before the boolean. A `top`/`bot` of None means
        `width_trench`. `cross_section` is accepted and **deprecated**: gdsfactory9
        uses it only for `cross_section.add_bbox(c)` (a slab rectangle around the
        cell), which gdsfactory10 does not model — a profile's slab is a swept section
        (the divergence record).
    """
    return cf.add_trenches(
        component=component,
        layer_component=layer_component,
        layer_trench=layer_trench,
        width_trench=width_trench,
        cross_section=cross_section,
        top=top,
        bot=bot,
        right=right,
        left=left,
        bbox="bbox",
    )


@gf.cell
def add_trenches90():
    """`add_trenches` on a `bend_euler` with no trench top or left and a full
    right trench (gdsfactory9's alias).

    Args:
    """
    return cf.add_trenches90(add_trenches="add_trenches", bend_euler="bend_euler")
