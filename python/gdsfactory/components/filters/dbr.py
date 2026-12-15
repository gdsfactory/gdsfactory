import gdsfactory as gf
from gdsfactory.component_functions.couplers._helpers import snap2
from gdsfactory.component_functions.tapers._helpers import core, profile
from gdsfactory.component_functions.waveguides.straight import straight
from gdsfactory.component_functions.xsections import strip
import gdsfactory.component_functions as cf

from gdsfactory.component_functions.filters.dbr import PERIOD, W0, DW


@gf.cell
def dbr_cell(
    w1=W0 - DW / 2,
    w2=W0 + DW / 2,
    l1=PERIOD / 2,
    l2=PERIOD / 2,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
):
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
    return cf.dbr_cell(w1=w1, w2=w2, l1=l1, l2=l2, cross_section=cross_section)


@gf.cell
def dbr(
    w1=W0 - DW / 2,
    w2=W0 + DW / 2,
    l1=PERIOD / 2,
    l2=PERIOD / 2,
    n=10,
    straight_length=0.01,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
):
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
