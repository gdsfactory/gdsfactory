import gdsfactory as gf
import gdsfactory.component_functions as cf
import gdsfactory.typings as gt

__all__ = ["fiber_array"]


@gf.cell
def fiber_array(
    n: int = 8,
    pitch: float = 127.0,
    core_diameter: float = 10.0,
    cladding_diameter: float = 125.0,
    layer_core: gt.LayerSpec = "WG",
    layer_cladding: gt.LayerSpec = "WGCLAD",
) -> gf.Component:
    """Returns a fiber array.

    Args:
        n: number of fibers.
        pitch: spacing.
        core_diameter: 10um.
        cladding_diameter: in um.
        layer_core: layer spec for fiber core.
        layer_cladding: layer spec for fiber cladding.

    ```text
        pitch
         <->
        _________
       |         | lid
       | o o o o |
       |         | base
       |_________|
          length
    ```

    Notes:
        `n` fibers `pitch` apart along x, ports `F0` .. `F<n-1>`.
    """
    return cf.fiber_array(
        n=n,
        pitch=pitch,
        core_diameter=core_diameter,
        cladding_diameter=cladding_diameter,
        layer_core=layer_core,
        layer_cladding=layer_cladding,
        circle="circle",
    )
