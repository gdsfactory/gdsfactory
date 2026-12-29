"""containers.array_component: gdsfactory-compatible cells rebuilt with gdsfactory10."""

from collections.abc import Callable, Sequence

import gdsfactory as gf
import gdsfactory.typings as gt

__all__ = ["array"]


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
    post_process: Sequence[Callable[..., None]] | None = None,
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

    component = gf.get_component(component)

    if size is not None:
        if column_pitch == 0 or row_pitch == 0:
            raise ValueError("Array size requires nonzero pitch on both axes")
        columns = max(int(size[0] / abs(column_pitch)), 1)
        rows = max(int(size[1] / abs(row_pitch)), 1)
    if isinstance(component, str) or callable(component):
        component = gf.get_component(component)
    if rows > 1 and row_pitch == 0:
        raise ValueError(f"rows = {rows} > 1 require nonzero row_pitch")
    if columns > 1 and column_pitch == 0:
        raise ValueError(f"columns = {columns} > 1 require nonzero column_pitch")
    c = gf.Component("array")
    # **One array reference**, as gdsfactory places one: the array is a property
    # of the placement (`na`/`nb` and the pitches), not N separate instances, so
    # the netlist names one `pad` and the store caches one child. The array's
    # ports are the child's, one set per element, element-major.
    ref = c.add_ref(
        component,
        columns=columns,
        rows=rows,
        column_pitch=column_pitch,
        row_pitch=row_pitch,
    )
    if centered:
        (xmin, ymin), (xmax, ymax) = c.bbox
        ref.move((-(xmin + xmax) / 2, -(ymin + ymax) / 2))
    if add_ports:
        base = list(ref.ports)[: len(component.ports)]
        for iy in range(rows):
            for ix in range(columns):
                for index, port in enumerate(component.ports):
                    c.add_port(
                        f"{port.name}_{iy + 1}_{ix + 1}",
                        port=base[index].moved(ix * column_pitch, iy * row_pitch),
                    )
        # A pin per port, as gdsfactory pins each electrical port; the `pad`
        # connection point (not an electrical port there) is left unpinned.
        for name in c.ports.names():
            if name.rsplit("_", 2)[0] != "pad":
                c.add_pin(name, [name])
    if auto_rename_ports:
        from gdsfactory.port import auto_rename_ports as _auto_rename

        c = _auto_rename(c)
    if post_process:
        for f in post_process:
            f(c)
    return c
