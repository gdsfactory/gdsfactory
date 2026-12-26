import gdsfactory as gf
import gdsfactory.component_functions as cf
from gdsfactory.component_functions.filters.dbr import DW, PERIOD, W0

__all__ = ["dbr", "dbr_cell"]


@gf.cell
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
        One Bragg period: `l1` of width `w1`, then `l2` of width `w2`, both on
        `cross_section` at that width.
    """
    return cf.dbr_cell(w1=w1, w2=w2, l1=l1, l2=l2, cross_section=cross_section)


@gf.cell
def dbr(
    w1: float = W0 - DW / 2,
    w2: float = W0 + DW / 2,
    l1: float = PERIOD / 2,
    l2: float = PERIOD / 2,
    n: int = 10,
    straight_length: float = 0.01,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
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
    return cf.dbr(
        w1=w1,
        w2=w2,
        l1=l1,
        l2=l2,
        n=n,
        straight_length=straight_length,
        cross_section=cross_section,
        dbr_cell="dbr_cell",
        straight="straight",
    )
