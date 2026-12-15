"""filters.dbr: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import gdsfactory as gf
import gdsfactory.typings as gt
from gdsfactory.component_functions.couplers._helpers import snap2
from gdsfactory.component_functions.tapers._helpers import core, profile

__all__ = ["PERIOD", "dbr", "dbr_cell"]

PERIOD = 0.318


W0, DW = 0.5, 0.1


def dbr_cell(
    w1: float = W0 - DW / 2,
    w2: float = W0 + DW / 2,
    l1: float = PERIOD / 2,
    l2: float = PERIOD / 2,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
) -> gf.Component:
    """Distributed Bragg Reflector unit cell.

    Args:
        w1: thin width in um.
        w2: thick width in um.
        l1: thin length in um.
        l2: thick length in um.
        cross_section: cross_section spec.

    ```text
           l1      l2
        <-----><-------->
                _________
        _______|
    ```

    ```text
          w1       w2
        _______
               |_________
    ```

    Notes:
        One Bragg period: `l1` of width `w1`, then `l2` of width `w2`.
    """
    cross_section = gf.get_cross_section(cross_section)
    l1, l2 = gf.snap.snap_to_grid(l1), gf.snap.snap_to_grid(l2)
    w1, w2 = snap2(w1), snap2(w2)
    layer, _ = core(cross_section)
    c = gf.Component("dbr_cell")
    c.add_rectangle(layer, 0, -w1 / 2, l1, w1 / 2)
    c.add_rectangle(layer, l1, -w2 / 2, l1 + l2, w2 / 2)
    c.add_port("o1", 0, 0, 180, profile(cross_section, w1))
    c.add_port("o2", l1 + l2, 0, 0, profile(cross_section, w2))
    return c


def dbr(
    w1: float = W0 - DW / 2,
    w2: float = W0 + DW / 2,
    l1: float = PERIOD / 2,
    l2: float = PERIOD / 2,
    n: int = 10,
    straight_length: float = 0.01,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
    *,
    dbr_cell: gt.ComponentSpecOrComponent,
    straight: gt.ComponentSpecOrComponent,
) -> gf.Component:
    """Distributed Bragg Reflector.

    Args:
        w1: thin width in um.
        w2: thick width in um.
        l1: thin length in um.
        l2: thick length in um.
        n: number of periods.
        straight_length: length of the straight section between cutbacks.
        cross_section: cross_section spec.

    ```text
           l1      l2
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
        `n` `dbr_cell`s in a row, with a short straight at each end. Like
        gdsfactory9's, only the west port `o1` is exposed.
    """
    cross_section = gf.get_cross_section(cross_section)
    c = gf.Component("dbr")
    period = gf.snap.snap_to_grid(l1) + gf.snap.snap_to_grid(l2)
    cell = gf.get_cell(dbr_cell)(
        w1=w1, w2=w2, l1=l1, l2=l2, cross_section=cross_section
    )
    cells = [(c << cell).movex(i * period) for i in range(n)]
    stub = gf.get_cell(straight)(length=straight_length, cross_section=cross_section)
    # A stub on each end of the cell, then the east one past the last period.
    west = (c << stub).connect("o1", cell.ports["o1"], allow_width_mismatch=True)
    east = (c << stub).connect("o1", cell.ports["o2"], allow_width_mismatch=True)
    east.xmin = cells[-1].xmax
    c.add_port("o1", port=west["o2"])
    return c
