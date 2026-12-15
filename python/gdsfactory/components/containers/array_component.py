from collections.abc import Callable, Sequence
from typing import Any

import gdsfactory as gf
import gdsfactory.component_functions as cf
import gdsfactory.typings as gt

__all__ = ["array"]


@gf.cell
def array(
    component: gt.ComponentSpecOrComponent = "pad",
    columns: int = 6,
    rows: int = 1,
    column_pitch: float = 150.0,
    row_pitch: float = 150.0,
    add_ports: bool = True,
    centered: bool = False,
    size: tuple[float, float] | None = None,
    auto_rename_ports: bool = False,
    post_process: Sequence[Callable[..., Any]] | None = None,
) -> gf.Component:
    """Returns a Component containing a regular array of references.

    For an editable array, use `Component.add_ref()` and change the reference's
    `na` (columns) and `nb` (rows). See
    [Resizing an existing array](https://gdsfactory.github.io/gdsfactory/notebooks/01_references/#resizing-an-existing-array).

    Args:
        component: to replicate.
        columns: in x.
        rows: in y.
        column_pitch: pitch between columns.
        row_pitch: pitch between rows.
        add_ports: add ports from component into the array.
        centered: center the array around the origin.
        size: Optional x, y size. Overrides columns and rows.
        auto_rename_ports: True to auto rename ports.
        post_process: function to apply to the array after creation.

    Raises:
        ValueError: If columns > 1 and spacing[0] = 0.
        ValueError: If rows > 1 and spacing[1] = 0.

        2 rows x 4 columns

    ```text
          column_pitch
          <---------->
         ___        ___       ___        ___
        |   |      |   |     |   |      |   |
        |___|      |___|     |___|      |___|
    ```

    ```text
         ___        ___       ___        ___
        |   |      |   |     |   |      |   |
        |___|      |___|     |___|      |___|
    ```

    Notes:
        A `columns` x `rows` array of `component` at the pitches, its ports
        promoted `{name}_{row}_{col}` (gdsfactory9's `array`). gdsfactory9's `size=(x,
        y)` picks `columns`/`rows` from the pitches.
    """
    return cf.array(
        component=component,
        columns=columns,
        rows=rows,
        column_pitch=column_pitch,
        row_pitch=row_pitch,
        add_ports=add_ports,
        centered=centered,
        size=size,
        auto_rename_ports=auto_rename_ports,
        post_process=post_process,
    )
