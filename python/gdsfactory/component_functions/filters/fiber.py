"""filters.fiber: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import gdsfactory as gf
import gdsfactory.typings as gt
from gdsfactory.component_functions.layers import get_layer

__all__ = ["fiber"]


def fiber(
    core_diameter: float = 10.0,
    cladding_diameter: float = 125.0,
    layer_core: gt.LayerSpec = "WG",
    layer_cladding: gt.LayerSpec = "WGCLAD",
    *,
    circle: gt.ComponentSpecOrComponent,
) -> gf.Component:
    """Returns a fiber.

    Args:
        core_diameter: in um.
        cladding_diameter: in um.
        layer_core: layer spec for fiber core.
        layer_cladding: layer spec for fiber cladding.

    Notes:
        A fiber's footprint: core and cladding circles, port `F0` at the
        centre.
    """
    c = gf.Component("fiber")
    # Named children, as gdsfactory places `circle` cells: a child realized
    # inline has no settings-bearing name yet, and two of them at one place then
    # derive the same instance name and one vanishes from the netlist.
    c << gf.get_cell(circle)(radius=core_diameter / 2, layer=layer_core)
    c << gf.get_cell(circle)(radius=cladding_diameter / 2, layer=layer_cladding)
    c.add_port("F0", 0, 0, 0, gf.rect(get_layer(layer_core), core_diameter))
    return c
