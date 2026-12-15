import gdsfactory as gf
import gdsfactory.component_functions as cf
import gdsfactory.typings as gt

__all__ = ["fiber"]


@gf.cell
def fiber(
    core_diameter: float = 10.0,
    cladding_diameter: float = 125.0,
    layer_core: gt.LayerSpec = "WG",
    layer_cladding: gt.LayerSpec = "WGCLAD",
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
    return cf.fiber(
        core_diameter=core_diameter,
        cladding_diameter=cladding_diameter,
        layer_core=layer_core,
        layer_cladding=layer_cladding,
        circle="circle",
    )
