"""gdsfactory10's mirror of gdsfactory9's ``read/from_gdspaths.py``.

Re-modeled to `gdsfactory.read_gds`: gdsfactory9's `import_gds` is not ported, so a
GDS path is read with the Rust reader and placed, not re-imported as a cell.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from typing import Sequence

    from gdsfactory.typings import ComponentOrPath, PathType


import pathlib

from gdsfactory._gdsf import Component, read_top_cell
from gdsfactory._migration import mirrors

__all__ = ["from_gdsdir", "from_gdspaths"]


@mirrors("gdsfactory.read.from_gdspaths.from_gdsdir")
def from_gdsdir(dirpath: PathType) -> Component:
    """Merge a directory's GDS files into one component, as gdsfactory9's.

    Args:
        dirpath: Directory path.

    Returns:
        Resulting component.

    Example:
        ```gdsf
        import pathlib
        from gdsfactory.read.from_gdspaths import from_gdsdir

        d = pathlib.Path("empty_gds_dir")
        d.mkdir(exist_ok=True)
        from_gdsdir(d).name
        ```
    """
    dirpath = pathlib.Path(dirpath)
    if not dirpath.exists():
        raise ValueError(f"{dirpath} does not exist")
    return from_gdspaths(list(dirpath.glob("*.gds")))


@mirrors("gdsfactory.read.from_gdspaths.from_gdspaths")
def from_gdspaths(cells: Sequence[ComponentOrPath]) -> Component:
    """Merge components or GDS files into one component, as gdsfactory9's.

    A `str`/`Path` is read with `gdsfactory.read_gds`; a `Component` is placed as
    itself.

    Args:
        cells: List of gdspaths or Components.

    Returns:
        Resulting component.

    Example:
        ```gdsf
        import gdsfactory as gf
        from gdsfactory.read.from_gdspaths import from_gdspaths

        c = from_gdspaths([gf.components.straight(length=5), gf.components.bend_euler()])
        c.plot()
        ```
    """
    component = Component("merged")
    for cell in cells:
        if isinstance(cell, (str, pathlib.Path)):
            cell = read_top_cell(str(cell))
        component << cell
    return component
