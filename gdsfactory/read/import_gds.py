from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import Any

import kfactory as kf
from kfactory import utilities

from gdsfactory._kcl import temporary_kcl
from gdsfactory.component import Component, _fix_pin_metadata
from gdsfactory.typings import PostProcesses


@contextmanager
def _remove_new_cells_on_error() -> Iterator[None]:
    """Delete the cells added to the active ``kf.kcl`` if the body raises.

    Cells that existed on entry are never deleted. The original exception is
    always re-raised unchanged.
    """
    kcl = kf.kcl
    layout = kcl.layout
    existing = {c.cell_index(): c.name for c in layout.each_cell()}
    # where each name resolves now (older duplicates may share a name)
    lookup = {
        name: cell.cell_index() if (cell := layout.cell(name)) is not None else None
        for name in set(existing.values())
    }
    try:
        yield
    except BaseException:
        # a failing cleanup must not mask the original exception
        with suppress(Exception):
            new = [c for c in layout.each_cell() if c.cell_index() not in existing]
            clashing = {c.name for c in new} & set(existing.values())
            # delete_cell also drops the instances of the deleted cell, so the
            # order does not matter; it keeps kfactory's cell registry in sync.
            for ci in [c.cell_index() for c in new]:
                with suppress(Exception):
                    kcl.delete_cell(ci)
            # Deleting a cell that shares its name with an older one drops the
            # name from KLayout's name lookup. Renaming registers a cell again,
            # and the last one renamed wins, so the cell the name resolved to
            # before goes last.
            for name in clashing:
                cis = [ci for ci, n in existing.items() if n == name]
                cis.sort(key=lambda ci, name=name: ci == lookup[name])
                for ci in cis:
                    layout.rename_cell(ci, f"{name}$import_gds_tmp")
                    layout.rename_cell(ci, name)
        raise


def import_gds(
    gdspath: str | Path,
    cellname: str | None = None,
    post_process: PostProcesses | None = None,
    rename_duplicated_cells: bool = False,
    skip_new_cells: bool = False,
) -> Component:
    """Reads a GDS file and returns a Component.

    Args:
        gdspath: path to GDS file.
        cellname: name of the cell to return. Defaults to top cell.
        post_process: function to run after reading the GDS file.
        rename_duplicated_cells: if True, rename duplicated cells. By default appends $n to the cell name.
        skip_new_cells: if True, skip new cells that conflict with existing ones.

    """
    options = utilities.load_layout_options()
    options.warn_level = 0

    if skip_new_cells:
        options.cell_conflict_resolution = (
            kf.kdb.LoadLayoutOptions.CellConflictResolution.SkipNewCell
        )
    elif rename_duplicated_cells:
        options.cell_conflict_resolution = (
            kf.kdb.LoadLayoutOptions.CellConflictResolution.RenameCell
        )

    with temporary_kcl(str(gdspath)) as temp_kcl:
        temp_kcl.read(gdspath, options=options)

        if cellname is None:
            if len(temp_kcl.layout.top_cells()) > 1:
                raise ValueError(
                    "GDS file has multiple top cells. Use cellname to select a specific one, or use gf.read.import_gds_multiple_top_cells instead.\n"
                    + f"Top cells: {[c.name for c in temp_kcl.layout.top_cells()]}"
                )
            cellname = temp_kcl.layout.top_cell().name

        kcell = temp_kcl[cellname]

        if hasattr(temp_kcl, "cross_sections"):
            for cross_section in temp_kcl.cross_sections.cross_sections.values():
                kf.kcl.get_base_cross_section(cross_section)

        with _remove_new_cells_on_error():
            c = kcell_to_component(
                kcell, rename_duplicated_cells=rename_duplicated_cells
            )
            for pp in post_process or []:
                pp(c)

        return c


def kcell_to_component(
    kcell: kf.kcell.ProtoTKCell[Any],
    *,
    rename_duplicated_cells: bool = False,
) -> Component:
    kcell.set_meta_data()
    _fix_pin_metadata(kcell)

    for ci in kcell.called_cells():
        kcell.kcl[ci].set_meta_data()
        _fix_pin_metadata(kcell.kcl[ci])

    if rename_duplicated_cells:
        c = Component(kdb_cell=kf.kcl.create_cell(kcell.name, allow_duplicate=True))
    else:
        c = Component()
        c.name = kcell.name
    c.kdb_cell.copy_tree(kcell.kdb_cell)
    c.copy_meta_info(kcell.kdb_cell)
    c.get_meta_data()

    for ci in c.called_cells():
        c.kcl[ci].get_meta_data()

    return c


def import_gds_with_conflicts(
    gdspath: str | Path,
    cellname: str | None = None,
) -> Component:
    """Reads a GDS file and returns a Component.

    Args:
        gdspath: path to GDS file.
        cellname: name of the cell to return. Defaults to top cell.

    Modes:
        AddToCell: Add content to existing cell. Content of new cells is simply added to existing cells with the same name.
        OverwriteCell: The old cell is overwritten entirely (including child cells which are not used otherwise)
        RenameCell: The new cell will be renamed to become unique
        SkipNewCell: The new cell is skipped entirely (including child cells which are not used otherwise)
    """
    return import_gds(gdspath, cellname=cellname, rename_duplicated_cells=True)


def import_gds_multiple_top_cells(
    gdspath: str | Path,
    cellnames: list[str] | None = None,
    post_process: PostProcesses | None = None,
    rename_duplicated_cells: bool = False,
    skip_new_cells: bool = False,
) -> dict[str, Component]:
    """Reads a GDS file and returns a dictionary of its top cells as Components.

    Args:
        gdspath: path to GDS file.
        cellnames: list of names of the cells to return. Defaults to all top cells.
        post_process: list of post-processing functions to apply to each cell.
        rename_duplicated_cells: if True, renames duplicated cells instead of raising an error.
        skip_new_cells: if True, skips new cells instead of raising an error.

    Returns:
        dict of cellname to Component.

    Raises:
        ValueError: if any of the provided cellnames are not found among the top cells.

    """
    options = utilities.load_layout_options()
    options.warn_level = 0

    if skip_new_cells:
        options.cell_conflict_resolution = (
            kf.kdb.LoadLayoutOptions.CellConflictResolution.SkipNewCell
        )
    elif rename_duplicated_cells:
        options.cell_conflict_resolution = (
            kf.kdb.LoadLayoutOptions.CellConflictResolution.RenameCell
        )

    with temporary_kcl(str(gdspath)) as temp_kcl:
        temp_kcl.read(gdspath, options=options)

        components = {}

        kcells = temp_kcl.layout.top_cells()

        if cellnames is not None:
            # Validate provided cellnames and surface all invalid names at once
            available_cellnames = {kcell.name for kcell in kcells}
            missing = set(cellnames) - available_cellnames
            if missing:
                raise ValueError(
                    "Unknown cellnames requested. These names are not present in the GDS top cells: "
                    + ", ".join(sorted(missing))
                    + ".\n"
                    + f"Available top cells: {sorted(available_cellnames)}"
                )
            # Filter kcells to include only those specified in cellnames
            kcells = [kcell for kcell in kcells if kcell.name in cellnames]

        with _remove_new_cells_on_error():
            for kcell in kcells:
                components[kcell.name] = kcell_to_component(
                    temp_kcl[kcell.name],
                    rename_duplicated_cells=rename_duplicated_cells,
                )  # Convert each kcell to Component class and store in dictionary using its name as the key

            for pp in post_process or []:
                for c in components.values():
                    pp(c)

        return components
