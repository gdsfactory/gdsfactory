import gdsfactory as gf
from gdsfactory.component_functions.bends.bend_s import bend_s
from gdsfactory.component_functions.mmis.mmi1x2 import mmi1x2
import gdsfactory.component_functions as cf


@gf.cell
def splitter_chain(columns=3, splitter="mmi1x2", bend="bend_s"):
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
