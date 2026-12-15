"""filters.dbr_tapered: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import gdsfactory as gf
import gdsfactory.typings as gt
from gdsfactory.component_functions.couplers._helpers import snap2
from gdsfactory.component_functions.layers import layer_name
from gdsfactory.component_functions.tapers._helpers import core
from gdsfactory.component_functions.xsections import strip

__all__ = ["dbr_tapered"]


def dbr_tapered(
    length: float = 10.0,
    period: float = 0.85,
    dc: float = 0.5,
    w1: float = 0.4,
    w2: float = 1.0,
    taper_length: float = 20.0,
    fins: bool = False,
    fin_size: tuple[float, float] = (0.2, 0.05),
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
    *,
    rectangle: gt.ComponentSpecOrComponent,
    straight: gt.ComponentSpecOrComponent,
    taper: gt.ComponentSpecOrComponent,
) -> gf.Component:
    """Distributed Bragg Reflector Cell class.

    Tapers the input straight to a
    periodic straight structure with varying width (1-D photonic crystal).

    Args:
        length:
        period:
        dc:
        w1:
        w2:
        taper_length:
        fins:
        fin_size:
        cross_section:

       length: Length of the DBR region.
       period: Period of the repeated unit.
       dc: Duty cycle of the repeated unit (must be a float between 0 and 1.0).
       w1: thin section width. w1 = 0 corresponds to disconnected periodic blocks.
       w2: wide section width.
       taper_length: between the input/output straight and the DBR region.
       fins: If `True`, adds fins to the input/output straights.
       fin_size: Specifies the x- and y-size of the `fins`. Defaults to 200 nm x 50 nm
       cross_section: cross_section spec.

    ```text
                 period
        <-----><-------->
                _________
        _______|
    ```

    ```text
          w1       w2       ...  n times
        _______
               |_________
    ```

    Notes:
        A tapered DBR: a `w1` straight of `length` centred on the origin,
        tapered to `w2` over `taper_length` at both ends, under a row of `w2`
        teeth `period` apart (duty cycle `dc`), with optional fins at the ends.
    """
    cross_section = gf.get_cross_section(cross_section)
    fin_size_x, fin_size_y = fin_size
    c = gf.Component("dbr_tapered")
    layer, _ = core(cross_section)
    taper_in = c << gf.get_cell(taper)(
        length=taper_length, width1=w2, width2=w1, cross_section=cross_section
    )
    middle = c << gf.get_cell(straight)(length=length, cross_section=strip(width=w1))
    middle.x = 0
    middle.y = 0
    taper_out = c << gf.get_cell(taper)(
        length=taper_length, width1=w1, width2=w2, cross_section=cross_section
    )
    taper_in.connect("o2", middle["o1"], allow_width_mismatch=True)
    taper_out.connect("o1", middle["o2"], allow_width_mismatch=True)
    num = int((2 * taper_length + length) // period)
    size_x, size_y = snap2(period * dc), snap2(w2)
    tooth = gf.get_cell(rectangle)(size=(size_x, size_y), layer=layer_name(layer))
    # gdsfactory places the teeth as one array reference centred on the
    # origin; here they are separate references at the same places.
    dx = gf.snap.snap_to_grid(-((num - 1) * period + size_x) / 2)
    dy = gf.snap.snap_to_grid(-size_y / 2)
    for i in range(num):
        (c << tooth).move((dx + i * period, dy))
    if fins:
        fin = gf.get_cell(rectangle)(
            size=(fin_size_x, fin_size_y), layer=layer_name(layer), centered=True
        )
        num_fins = int(w2 // (2 * fin_size_y))
        y0 = -num_fins * (2 * fin_size_y) / 2.0 + fin_size_y / 2.0
        xend = 2 * taper_length + length
        for i in range(num_fins):
            y = y0 + i * 2 * fin_size_y
            (c << fin).move((fin_size_x / 2.0 - taper_length, y + fin_size_y / 2.0))
            (c << fin).move(
                (xend - fin_size_x / 2.0 - taper_length, y + fin_size_y / 2.0)
            )
    c.add_port("o1", port=taper_in["o1"])
    c.add_port("o2", port=taper_out["o2"])
    return c
