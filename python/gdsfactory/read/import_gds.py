"""gdsfactory10's mirror of gdsfactory9's ``read/import_gds.py``.

Re-modeled over the Rust `gdsfactory.read_gds`, which returns every cell in the file:
gdsfactory9's `import_gds` reads into a fresh kfactory layout with conflict
resolution options that cannot fire there; gdsfactory10 reads each file on its own.
"""

from __future__ import annotations

import pathlib
import typing
from typing import TYPE_CHECKING, Annotated

from gdsfactory._gdsf import read_gds
from gdsfactory._migration import MirrorRemoved, mirrors
from gdsfactory._removed import module_getattr, removed

if TYPE_CHECKING:
    from pathlib import Path

    import gdsfactory as gf
    from gdsfactory._gdsf import Component
    from gdsfactory.typings import PostProcesses


__all__ = [
    "import_gds",
    "import_gds_multiple_top_cells",
    "import_gds_with_conflicts",
    "import_oas",
]


def _is_oasis_file(path: str | pathlib.Path) -> bool:
    """Whether `path` holds an OASIS stream, by its magic bytes."""
    try:
        with open(path, "rb") as handle:
            return handle.read(13) == b"%SEMI-OASIS\r\n"
    except OSError:
        return False


def _warn_oasis_through_gds(path: str | pathlib.Path) -> None:
    """Warn when an OASIS file is read through a `*_gds` name: the canonical
    reader is the extension-agnostic one (`Component.read`)."""
    import warnings

    if _is_oasis_file(path):
        warnings.warn(
            f"{path} is an OASIS file but is being read through a GDS path; "
            "use Component.read or import_oas",
            DeprecationWarning,
            stacklevel=3,
        )


_NO_CONFLICT = "KLayout's conflict resolution applies to cells already in the target layout, and gdsfactory reads into a fresh temporary layout, so the option has no observable effect in 9.51 either; gdsfactory10 reads each file on its own, with no shared layout to conflict with"


def _read_cells(path: str | pathlib.Path) -> list[Component]:
    try:
        return read_gds(str(path))
    except OSError as error:
        raise RuntimeError(str(error)) from error


def _top_cells(cells: list[Component]) -> list[Component]:
    """The cells no other cell in the file places, in file order."""
    referenced = {name for cell in cells for name in cell.called_cells()}
    return [cell for cell in cells if cell.cell_name() not in referenced]


@mirrors(
    "gdsfactory.read.import_gds.import_gds",
    removed={
        "rename_duplicated_cells": _NO_CONFLICT,
        "skip_new_cells": _NO_CONFLICT,
    },
)
def import_gds(
    gdspath: str | Path,
    cellname: str | None = None,
    post_process: PostProcesses | None = None,
    rename_duplicated_cells: Annotated[bool, MirrorRemoved(_NO_CONFLICT)] = False,
    skip_new_cells: Annotated[bool, MirrorRemoved(_NO_CONFLICT)] = False,
) -> Component:
    """Read a layout file and return a cell, as gdsfactory9's ``import_gds``.

    Re-modeled over the format-agnostic `Component.read`: a `.gds` or `.oas`
    file is read (the format comes from the bytes, never the name), so an
    OASIS file handled here warns — `import_oas` is the named path.

    `cellname` selects one cell (default the top cell); a missing name is a
    `ValueError`, and so is a file with more than one top cell and no
    `cellname`, as gdsfactory9's. Each `post_process` function is called on
    the cell before it is returned.

    Args:
        gdspath: path to GDS file.
        cellname: name of the cell to return. Defaults to top cell.
        post_process: function to run after reading the GDS file.
        rename_duplicated_cells: [removed: KLayout's conflict resolution applies to cells already in the target layout, and gdsfactory9 reads into a fresh temporary layout, so the option has no observable effect in 9.51 either; gdsfactory10 reads each file on its own, with no shared layout to conflict with] Rename all duplicated cells.
        skip_new_cells: [removed: KLayout's conflict resolution applies to cells already in the target layout, and gdsfactory9 reads into a fresh temporary layout, so the option has no observable effect in 9.51 either; gdsfactory10 reads each file on its own, with no shared layout to conflict with] Skip new cells on conflict.

    Returns:
        Resulting component.

    Example:
        ```gdsf
        import gdsfactory as gf
        from gdsfactory.read.import_gds import import_gds

        gf.write_gds([gf.components.straight(length=10)], "imported.gds")
        import_gds("imported.gds").plot()
        ```
    """
    import gdsfactory as gf

    _warn_oasis_through_gds(gdspath)
    if cellname is None:
        tops = _top_cells(_read_cells(gdspath))
        if len(tops) > 1:
            raise ValueError(
                "GDS file has multiple top cells. Use cellname to select a specific one, or use gf.read.import_gds_multiple_top_cells instead.\n"
                + f"Top cells: {[cell.cell_name() for cell in tops]}"
            )
        if not tops:
            raise ValueError(f"{gdspath} holds no cells")
        # Select from the same parse that established uniqueness. Reopening
        # the path here could return a different layout entirely.
        component = tops[0]
    else:
        try:
            component = gf.Component.read(gdspath, cellname)
        except OSError as error:
            raise RuntimeError(str(error)) from error
    for pp in post_process or []:
        pp(component)
    return component


def import_oas(
    oaspath: str | pathlib.Path, cellname: str | None = None
) -> gf.Component:
    """Read an OASIS file and return a cell (a gdsfactory10 addition: gdsfactory9 has
    no OASIS-named reader).

    Alias of the format-agnostic `Component.read`; `cellname` selects one cell
    (default the last, the top cell).
    """
    import gdsfactory as gf

    try:
        return gf.Component.read(oaspath, cellname)
    except OSError as error:
        raise RuntimeError(str(error)) from error


@mirrors(
    "gdsfactory.read.import_gds.import_gds_multiple_top_cells",
    removed={
        "rename_duplicated_cells": _NO_CONFLICT,
        "skip_new_cells": _NO_CONFLICT,
    },
)
def import_gds_multiple_top_cells(
    gdspath: str | Path,
    cellnames: list[str] | None = None,
    post_process: PostProcesses | None = None,
    rename_duplicated_cells: Annotated[bool, MirrorRemoved(_NO_CONFLICT)] = False,
    skip_new_cells: Annotated[bool, MirrorRemoved(_NO_CONFLICT)] = False,
) -> dict[str, Component]:
    """Every top cell in a GDS file, as `{name: cell}`, as gdsfactory9's.

    A top cell is one no other cell in the file places. `cellnames` selects a
    subset (default all); a name that is not a top cell is a `ValueError`.
    Each `post_process` function is called on every returned cell.

    Args:
        gdspath: path to GDS file.
        cellnames: list of names of the cells to return. Defaults to all top cells.
        post_process: list of post-processing functions to apply to each cell.
        rename_duplicated_cells: [removed: KLayout's conflict resolution applies to cells already in the target layout, and gdsfactory9 reads into a fresh temporary layout, so the option has no observable effect in 9.51 either; gdsfactory10 reads each file on its own, with no shared layout to conflict with] Rename all duplicated cells.
        skip_new_cells: [removed: KLayout's conflict resolution applies to cells already in the target layout, and gdsfactory9 reads into a fresh temporary layout, so the option has no observable effect in 9.51 either; gdsfactory10 reads each file on its own, with no shared layout to conflict with] Skip new cells on conflict.

    Returns:
        dict of cellname to Component.

    Example:
        ```gdsf
        import gdsfactory as gf
        from gdsfactory.read.import_gds import import_gds_multiple_top_cells

        gf.write_gds([gf.components.straight(length=10)], "multi.gds")
        list(import_gds_multiple_top_cells("multi.gds").keys())
        ```
    """
    tops = _top_cells(_read_cells(gdspath))
    if cellnames is not None:
        available = {cell.cell_name() for cell in tops}
        missing = set(cellnames) - available
        if missing:
            raise ValueError(
                "Unknown cellnames requested. These names are not present in the GDS top cells: "
                + ", ".join(sorted(missing))
                + ".\n"
                + f"Available top cells: {sorted(available)}"
            )
        tops = [cell for cell in tops if cell.cell_name() in cellnames]
    components = {cell.cell_name(): cell for cell in tops}
    for pp in post_process or []:
        for component in components.values():
            pp(component)
    return components


@mirrors("gdsfactory.read.import_gds.import_gds_with_conflicts")
def import_gds_with_conflicts(
    gdspath: str | Path, cellname: str | None = None
) -> Component:
    """Read a layout file, as gdsfactory9's ``import_gds_with_conflicts``.

    Re-modeled: there is no layout cache to conflict with, so this is
    `import_gds`.

    Args:
        gdspath: path to GDS file.
        cellname: name of the cell to return. Defaults to top cell. Modes:.

    Returns:
        Resulting component.

    Example:
        ```gdsf
        import gdsfactory as gf
        from gdsfactory.read.import_gds import import_gds_with_conflicts

        gf.write_gds([gf.components.straight(length=10)], "conflict.gds")
        import_gds_with_conflicts("conflict.gds").plot()
        ```
    """
    return import_gds(gdspath, cellname)


removed(
    "gdsfactory.read.import_gds",
    "kcell_to_component",
    "gdsfactory10 has no kfactory cell; imported GDS comes back as gdsfactory10 components",
)


def __getattr__(name: str) -> typing.Never:
    return module_getattr(__name__, name)
