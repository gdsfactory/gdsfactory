"""gdsfactory10's mirror of gdsfactory9's ``write_cells.py``.

Writes each cell of a GDS into its own file. gdsfactory9 walks a KLayout layout;
gdsfactory10 reads every cell with `gdsfactory.read_gds` and writes each with `write_gds`.
"""

from __future__ import annotations

import pathlib
from typing import TYPE_CHECKING

from gdsfactory._migration import mirrors

if TYPE_CHECKING:
    from pathlib import Path

    from gdsfactory.typings import PathType


__all__ = [
    "get_import_gds_script",
    "get_script",
    "script_prefix",
    "write_cells",
    "write_cells_recursively",
]

script_prefix = """
from pathlib import Path
from functools import partial
import gdsfactory as gf

add_ports_optical = partial(
    gf.add_ports.add_ports_from_markers_inside, pin_layer=(1, 0), port_layer=(2, 0)
)
add_ports_electrical = partial(
    gf.add_ports.add_ports_from_markers_inside, pin_layer=(41, 0), port_layer=(1, 0)
)
add_ports = gf.compose(add_ports_optical, add_ports_electrical)

"""
"""The import script's header, as in gdsfactory9."""


@mirrors("gdsfactory.write_cells.get_script")
def get_script(gdspath: PathType, module: str | None = None) -> str:
    """The import script for one fixed cell, as gdsfactory9's.

    Args:
        gdspath: fixed cell gdspath.
        module: if any includes plot directive.

    Returns:
        Formatted string result.

    Example:
        ```gdsf
        import gdsfactory as gf
        from gdsfactory.write_cells import get_script

        gf.write_gds([gf.components.straight(length=10)], "wg_fixed.gds")
        get_script("wg_fixed.gds").splitlines()[0]
        ```
    """
    from gdsfactory.name import clean_name

    gdspath = pathlib.Path(gdspath)
    cell = clean_name(gdspath.stem)
    gdspath = gdspath.stem + gdspath.suffix

    package = module.split(".")[0] if module and "." in module else module
    if module:
        return f"""

@gf.cell
def {cell}()->gf.Component:
    '''Returns {cell} fixed cell.

    Example:
        ```python
        import {package}

        c = {module}.{cell}()
        c.plot()
        ```
    '''
    return import_gds(gdsdir/{str(gdspath)!r})

"""

    return f"""

@gf.cell
def {cell}()->gf.Component:
    '''Returns {cell} fixed cell.'''
    return import_gds(gdsdir/{str(gdspath)!r})

"""


@mirrors("gdsfactory.write_cells.get_import_gds_script")
def get_import_gds_script(dirpath: PathType, module: str | None = None) -> str:
    """The import script for every GDS in a directory, as gdsfactory9's.

    Args:
        dirpath: fixed cell directory path.
        module: Optional plot directive to plot imported component.

    Returns:
        Formatted string result.

    Example:
        ```gdsf
        import pathlib
        import gdsfactory as gf
        from gdsfactory.write_cells import get_import_gds_script

        d = pathlib.Path("gds_dir")
        d.mkdir(exist_ok=True)
        gf.write_gds([gf.components.straight(length=10)], str(d / "wg.gds"))
        "def wg" in get_import_gds_script(d)
        ```
    """
    import logging

    dirpath = pathlib.Path(dirpath)
    if not dirpath.exists():
        raise ValueError(f"{str(dirpath.absolute())!r} does not exist.")
    gdspaths = list(dirpath.glob("*.gds")) + list(dirpath.glob("*.GDS"))
    if not gdspaths:
        raise ValueError(f"No GDS files found at {dirpath.absolute()!r}.")

    logging.getLogger(__name__).info(
        f"Writing {len(gdspaths)} cells from {dirpath.absolute()!r}"
    )
    script = [script_prefix]
    script += [f"gdsdir = Path({str(dirpath.absolute())!r})\n"]
    script += ["import_gds = partial(gf.import_gds, post_process=add_ports)\n"]
    script += sorted(get_script(gdspath, module=module) for gdspath in gdspaths)
    return "\n".join(script)


def _write_each(
    gdspath: PathType, dirpath: PathType | None, top_only: bool = False
) -> dict[str, pathlib.Path]:
    """Write every cell, or every top cell, of `gdspath` into its own GDS,
    returning the paths."""
    from gdsfactory._gdsf import read_gds, write_gds
    from gdsfactory._kcl import temporary_kcl
    from gdsfactory.read.import_gds import _top_cells

    try:
        components = read_gds(str(gdspath))
    except Exception as error:
        # gdsfactory wraps a read failure in a `RuntimeError` after cleaning up
        # its temp layout; gdsfactory10 reads all cells at once and has no temp layout.
        raise RuntimeError(f"failed to read {gdspath}: {error}") from error
    if top_only:
        components = _top_cells(components)
    dirpath = pathlib.Path(dirpath or pathlib.Path.cwd()).absolute()
    dirpath.mkdir(exist_ok=True, parents=True)
    gdspaths = {}
    with temporary_kcl("write_cells") as session:
        for component in components:
            out = dirpath / f"{component.name}.gds"
            write_gds(session, [component], str(out))
            gdspaths[component.name] = out
    return gdspaths


@mirrors("gdsfactory.write_cells.write_cells")
def write_cells(gdspath: PathType, dirpath: PathType | None = None) -> dict[str, Path]:
    """Write the top cells of a GDS into separate files, as gdsfactory9's.

    Args:
        gdspath: GDS file to write cells.
        dirpath: directory path to write GDS files to. Defaults to current working directory.

    Returns:
        gdspaths: dict of cell name to gdspath.

    Example:
        ```gdsf
        import pathlib
        import gdsfactory as gf
        from gdsfactory.write_cells import write_cells

        gf.write_gds([gf.components.straight(length=10)], "top.gds")
        out = pathlib.Path("split_top")
        len(write_cells("top.gds", dirpath=out))
        ```
    """
    return _write_each(gdspath, dirpath, top_only=True)


@mirrors("gdsfactory.write_cells.write_cells_recursively")
def write_cells_recursively(
    gdspath: PathType,
    dirpath: PathType | None = None,
) -> dict[str, Path]:
    """Write every cell of a GDS into separate files, as gdsfactory9's.

    Re-modeled: gdsfactory10 reads all cells at once (`read_gds`), not bottom-up.

    Args:
        gdspath: gds file to write cells from.
        dirpath: directory for the GDS file to write to.

    Returns:
        gdspaths: dict of cell name to gdspath.

    Example:
        ```gdsf
        import pathlib
        import gdsfactory as gf
        from gdsfactory.write_cells import write_cells_recursively

        gf.write_gds([gf.components.mzi()], "mzi_all.gds")
        out = pathlib.Path("split_all")
        len(write_cells_recursively("mzi_all.gds", dirpath=out))
        ```
    """
    return _write_each(gdspath, dirpath)
