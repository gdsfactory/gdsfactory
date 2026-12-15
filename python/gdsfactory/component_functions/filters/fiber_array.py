"""filters.fiber_array: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import gdsfactory as gf

from gdsfactory.component_functions.layers import get_layer
from gdsfactory.component_functions.shapes.circle import circle


def fiber_array(
    n=8,
    pitch=127.0,
    core_diameter=10.0,
    cladding_diameter=125.0,
    layer_core="WG",
    layer_cladding="WGCLAD",
    *,
    circle,
):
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
    c = gf.Component("fiber_array")
    core_circle = gf.get_cell(circle)(radius=core_diameter / 2, layer=layer_core)
    cladding = gf.get_cell(circle)(radius=cladding_diameter / 2, layer=layer_cladding)
    profile = gf.rect(get_layer(layer_core), core_diameter)
    for i in range(n):
        (c << core_circle).movex(i * pitch)
        (c << cladding).movex(i * pitch)
        c.add_port(f"F{i}", i * pitch, 0, 0, profile)
    return c
