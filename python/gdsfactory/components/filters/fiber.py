import gdsfactory as gf
from gdsfactory.component_functions.layers import get_layer
from gdsfactory.component_functions.shapes.circle import circle
import gdsfactory.component_functions as cf


@gf.cell
def fiber(
    core_diameter=10.0,
    cladding_diameter=125.0,
    layer_core="WG",
    layer_cladding="WGCLAD",
):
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
    return cf.fiber(
        core_diameter=core_diameter,
        cladding_diameter=cladding_diameter,
        layer_core=layer_core,
        layer_cladding=layer_cladding,
        circle="circle",
    )
