import gdsfactory as gf
from gdsfactory.component_functions import _geometry as geometry
from gdsfactory.component_functions.layers import get_layer
import gdsfactory.component_functions as cf


@gf.cell(symbol="straight")
def straight_piecewise(
    x=(0.0, 1.0, 2.0),
    widths=(0.5, 1.0, 0.5),
    layer="WG",
    sections=None,
    port_names=("o1", "o2"),
    name="core",
):
    """Create a component with a piecewise-defined straight waveguide.

    Args:
        x: X coordinates or a custom Path object.
        widths: Waveguide widths at each corresponding x.
        layer: Layer to extrude.
        sections: Additional cross-section sections to extrude.
        port_names: Port names for the waveguide.
        name: Name for the core (main) SectionSpec.

    Notes:
        A straight whose width varies piecewise with `x`, as gdsfactory9's
        `straight_piecewise`: the core varies, each `sections` band is a fixed
        `(layer, low, high)` offset section.
    """
    return cf.straight_piecewise(
        x=x,
        widths=widths,
        layer=layer,
        sections=sections,
        port_names=port_names,
        name=name,
    )
