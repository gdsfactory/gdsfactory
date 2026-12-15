import gdsfactory as gf
from gdsfactory.component_functions._geometry import clockwise, linspace
from gdsfactory.component_functions.layers import get_layer
import gdsfactory.component_functions as cf


@gf.cell
def nxn(
    west=1,
    east=4,
    north=0,
    south=0,
    xsize=8.0,
    ysize=8.0,
    wg_width=0.5,
    layer="WG",
    wg_margin=1.0,
    cross_section: gf.cross_section.CrossSectionSpec = None,
    port_type=None,
):
    """Returns a nxn component with nxn ports (west, east, north, south).

    Args:
        west: number of west ports.
        east: number of east ports.
        north: number of north ports.
        south: number of south ports.
        xsize: size in X.
        ysize: size in Y.
        wg_width: width of the straight ports.
        layer: layer.
        wg_margin: margin from straight to component edge.
        cross_section:
        port_type:

    ```text
            3   4
            |___|_
        2 -|      |- 5
           |      |
        1 -|______|- 6
            |   |
            8   7
    ```

    Notes:
        A box with `west`/`east`/`north`/`south` ports spread evenly on each
        side, named clockwise from the lowest west port. gdsfactory9's
        `cross_section` sets the ports' profile (and the box's layer/width).
    """
    return cf.nxn(
        west=west,
        east=east,
        north=north,
        south=south,
        xsize=xsize,
        ysize=ysize,
        wg_width=wg_width,
        layer=layer,
        wg_margin=wg_margin,
        cross_section=cross_section,
        port_type=port_type,
    )
