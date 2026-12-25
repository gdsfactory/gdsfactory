"""containers.splitter_chain: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import gdsfactory as gf
import gdsfactory.typings as gt

__all__ = ["splitter_chain"]


def splitter_chain(
    columns: int = 3,
    splitter: gt.ComponentSpecOrComponent = "mmi1x2",
    bend: gt.ComponentSpecOrComponent = "bend_s",
) -> gf.Component:
    """Chain of splitters.

    Args:
        columns: number of splitters to chain.
        splitter: splitter to chain.
        bend: bend to connect splitters.

    ```text
                 __o5
              __|
           __|  |__o4
      o1 _|  |__o3
          |__o2
    ```

    ```text
           __o2
      o1 _|
          |__o3
    ```

    Notes:
        A chain of `columns` `splitter`s, each fed by a `bend` from the upper
        output of the one before. Ports: `o1` the first input, then each splitter's
        lower output, then the last one's upper output.
    """
    c = gf.Component("splitter_chain")
    splitter = gf.get_cell(splitter)()
    bend = gf.get_cell(bend)()
    ref = c << splitter
    # From the top down, as a 1x2 splitter names them. A 2x2 has two inputs first.
    upper, lower = [
        port.name
        for port in splitter.ports
        if port.orientation == 0 and port.port_type in ("optical", "unspecified")
    ][:2]
    c.add_port("o1", port=ref["o1"])
    c.add_port("o2", port=ref[lower])
    for i in range(1, columns):
        b = (c << bend).connect("o1", ref[upper])
        ref = (c << splitter).connect("o1", b["o2"])
        c.add_port(f"o{i + 2}", port=ref[lower])
    c.add_port(f"o{columns + 2}", port=ref[upper])
    return c
