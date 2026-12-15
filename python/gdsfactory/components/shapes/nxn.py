import gdsfactory as gf
import gdsfactory.component_functions as cf
import gdsfactory.typings as gt

__all__ = ["nxn"]


@gf.cell
def nxn(
    west: int = 1,
    east: int = 4,
    north: int = 0,
    south: int = 0,
    xsize: float = 8.0,
    ysize: float = 8.0,
    wg_width: float = 0.5,
    layer: gt.LayerSpec = "WG",
    wg_margin: float = 1.0,
    cross_section: gf.cross_section.CrossSectionSpec | None = None,
    port_type: str | None = None,
) -> gf.Component:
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
