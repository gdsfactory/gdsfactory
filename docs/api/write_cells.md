# write_cells

*Generated from `@mirrors` docstrings by `scripts/gen_api_docs.py` (`just docs-gen`); do not edit by hand.*

4 mirrored callable(s) · 4 with runnable examples.

## `gdsfactory.write_cells.get_import_gds_script`

```python
def get_import_gds_script(dirpath: PathType, module: str | None = None) -> str
```

*Source: [`python/gdsfactory/write_cells.py:101`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/write_cells.py#L101)*

The import script for every GDS in a directory, as gdsfactory9's.

Args:
    dirpath: fixed cell directory path.
    module: Optional plot directive to plot imported component.

Returns:
    Formatted string result.

```gdsf
import pathlib
import gdsfactory as gf
from gdsfactory.write_cells import get_import_gds_script

d = pathlib.Path("gds_dir")
d.mkdir(exist_ok=True)
gf.write_gds([gf.components.straight(length=10)], str(d / "wg.gds"))
"def wg" in get_import_gds_script(d)
```

## `gdsfactory.write_cells.get_script`

```python
def get_script(gdspath: PathType, module: str | None = None) -> str
```

*Source: [`python/gdsfactory/write_cells.py:45`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/write_cells.py#L45)*

The import script for one fixed cell, as gdsfactory9's.

Args:
    gdspath: fixed cell gdspath.
    module: if any includes plot directive.

Returns:
    Formatted string result.

```gdsf
import gdsfactory as gf
from gdsfactory.write_cells import get_script

gf.write_gds([gf.components.straight(length=10)], "wg_fixed.gds")
get_script("wg_fixed.gds").splitlines()[0]
```

## `gdsfactory.write_cells.write_cells`

```python
def write_cells(gdspath: PathType, dirpath: PathType | None = None) -> dict[str, Path]
```

*Source: [`python/gdsfactory/write_cells.py:171`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/write_cells.py#L171)*

Write the top cells of a GDS into separate files, as gdsfactory9's.

Args:
    gdspath: GDS file to write cells.
    dirpath: directory path to write GDS files to. Defaults to current working directory.

Returns:
    gdspaths: dict of cell name to gdspath.

```gdsf
import pathlib
import gdsfactory as gf
from gdsfactory.write_cells import write_cells

gf.write_gds([gf.components.straight(length=10)], "top.gds")
out = pathlib.Path("split_top")
len(write_cells("top.gds", dirpath=out))
```

## `gdsfactory.write_cells.write_cells_recursively`

```python
def write_cells_recursively(gdspath: PathType, dirpath: PathType | None = None) -> dict[str, Path]
```

*Source: [`python/gdsfactory/write_cells.py:196`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/write_cells.py#L196)*

Write every cell of a GDS into separate files, as gdsfactory9's.

Re-modeled: gdsfactory10 reads all cells at once (`read_gds`), not bottom-up.

Args:
    gdspath: gds file to write cells from.
    dirpath: directory for the GDS file to write to.

Returns:
    gdspaths: dict of cell name to gdspath.

```gdsf
import pathlib
import gdsfactory as gf
from gdsfactory.write_cells import write_cells_recursively

gf.write_gds([gf.components.mzi()], "mzi_all.gds")
out = pathlib.Path("split_all")
len(write_cells_recursively("mzi_all.gds", dirpath=out))
```
