"""shapes.nxn: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import gdsfactory as gf
import gdsfactory.typings as gt
from gdsfactory.component_functions._geometry import clockwise, linspace
from gdsfactory.component_functions.layers import get_layer

__all__ = ["nxn"]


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
    c = gf.Component("nxn")
    if cross_section is not None:
        from gdsfactory.pdk import get_cross_section

        profile = get_cross_section(cross_section)
        core_layer, low, high = profile.bands()[0]
        layer, wg_width = core_layer, high - low
    else:
        profile = gf.rect(get_layer(layer), wg_width)
    lay = get_layer(layer)
    c.add_rectangle(lay, 0, 0, xsize, ysize)
    ports = []
    for count, fixed, along, angle in (
        (west, 0.0, ysize, 180),
        (east, xsize, ysize, 0),
        (north, ysize, xsize, 90),
        (south, 0.0, xsize, 270),
    ):
        if count <= 0:
            continue
        positions = (
            [along / 2]
            if count == 1
            else linspace(
                wg_margin + wg_width / 2, along - wg_margin - wg_width / 2, count
            )
        )
        for position in positions:
            x, y = (fixed, position) if angle in (0, 180) else (position, fixed)
            ports.append((x, y, angle))
    profile = profile if cross_section is not None else gf.rect(lay, wg_width)
    # The port-type prefix, as gdsfactory's `auto_rename_ports`.
    prefix = {"electrical": "e", "placement": "p"}.get(port_type, "o")
    # Rank clockwise but insert in side construction order. Use indices:
    # coincident ports must not collapse to a single coordinate key.
    ranked = clockwise([(*port, i) for i, port in enumerate(ports)])
    names = {i: f"{prefix}{number}" for number, (*_, i) in enumerate(ranked, 1)}
    for index, (x, y, angle) in enumerate(ports):
        c.add_port(names[index], x, y, angle, profile, port_type=port_type)
    return c
