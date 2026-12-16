import gdsfactory as gf
import gdsfactory.component_functions as cf
import gdsfactory.typings as gt

__all__ = ["splitter_chain"]


@gf.cell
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
    return cf.splitter_chain(columns=columns, splitter=splitter, bend=bend)
