"""Writing a component as GDS or OASIS, referenced cells resolved through the store."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import gdsfactory.typings as gt

import pathlib
from collections.abc import Sequence

from gdsfactory._gdsf import write_gds as _write_gds
from gdsfactory._session import _store


def _is_oasis_name(path: str | pathlib.Path) -> bool:
    """Whether `path`'s name is an OASIS one (`.oas`/`.oasis`)."""
    return str(path).endswith((".oas", ".oasis"))


def _warn_oasis_through_gds(path: str | pathlib.Path) -> None:
    """Warn when an OASIS path is handled by a `*_gds` writer: the canonical
    writer is the extension-agnostic `Component.write`."""
    import warnings

    if _is_oasis_name(path):
        warnings.warn(
            f"{path} is an OASIS file but is being written through a GDS path; "
            "use Component.write or write_oas",
            DeprecationWarning,
            stacklevel=3,
        )


def _write_layout(
    components: Sequence[gt.ComponentSpecOrComponent],
    path: str | pathlib.Path,
    *,
    format: str = "",
    parameterized_names: bool = True,
    project_prefix: bool = True,
    max_name_length: int | None = None,
    on_name_collision: str = "suffix",
    with_metadata: bool = True,
    strict_foreign: bool = False,
) -> None:
    """The canonical writer: `format` is `""` (from the path's extension),
    `"gds"` or `"oas"`."""
    _write_gds(
        _store(),
        list(components),
        str(path),
        parameterized_names,
        project_prefix,
        format,
        max_name_length,
        on_name_collision,
        with_metadata,
        strict_foreign,
    )


def write_gds(
    components: Sequence[gt.ComponentSpecOrComponent],
    path: str,
    *,
    parameterized_names: bool = True,
    project_prefix: bool = True,
    max_name_length: int | None = None,
    on_name_collision: str = "suffix",
    with_metadata: bool = True,
    strict_foreign: bool = False,
) -> None:
    """Write components to a `.gds` file, resolving referenced cells from the store.

    GDS only: `Component.write` is the canonical writer and chooses the format
    from the path, so a `.oas` path here warns.

    `parameterized_names` (default true) names a store realization after its
    factory and parameters, `demo.straight_L10_W0p5`, instead of the
    content-addressed `factory$hash`. `project_prefix`
    (default true) prefixes each such name with `[project].name` from
    `pyproject.toml`, dropped when there is none.

    A generated name is a structure name either way: encoded (a minus reads
    `m`, a dot `p`) and capped at 32 characters, the GDSII structure-name
    limit, keeping a prefix and eight hex digits of a digest when it does not
    fit. A structure name is printable ASCII without spaces, the OASIS
    n-string set required by standard GDSII/OASIS software: whitespace, control
    characters and non-ASCII characters in a kept name become `_`. A name is
    otherwise written as it is.

    One exception: `project_prefix` (default true) prefixes a generated name
    with `[project].name` and a dot, KLayout's `library.cell` spelling, so such
    a name is not inside `[A-Za-z0-9_]`. Pass `project_prefix=False`, or
    `max_name_length` (which maps the dot to `_`), for names a strict rule
    accepts.

    Set `max_name_length` (at least 10) to ask for another budget: it restricts
    every structure name to ASCII letters, digits and underscores, hashing
    overlong names, and it shapes the file only — the component's own `.name`
    keeps the default. `on_name_collision` selects deterministic suffixes
    ("suffix") or refusal ("error") before writing. Set `with_metadata=False`
    to omit the reserved context structure and the ports, info and settings it
    carries.
    """
    _warn_oasis_through_gds(path)
    _write_layout(
        components,
        path,
        format="gds",
        parameterized_names=parameterized_names,
        project_prefix=project_prefix,
        max_name_length=max_name_length,
        on_name_collision=on_name_collision,
        with_metadata=with_metadata,
        strict_foreign=strict_foreign,
    )


def write_oas(
    components: Sequence[gt.ComponentSpecOrComponent],
    path: str,
    *,
    parameterized_names: bool = True,
    project_prefix: bool = True,
    max_name_length: int | None = None,
    on_name_collision: str = "suffix",
    with_metadata: bool = True,
    strict_foreign: bool = False,
) -> None:
    """Write components to an OASIS (`.oas`) file, resolving referenced cells
    from the store (a gdsfactory10 addition: gdsfactory9 has no OASIS-named writer).

    Naming options are the same as for `write_gds`. OASIS text strings are
    printable ASCII (`0x20`..`0x7e`); a label with any other byte raises
    `ValueError` naming its text and layer instead of writing an unreadable
    file. GDS text strings are unrestricted.
    """
    _write_layout(
        components,
        path,
        format="oas",
        parameterized_names=parameterized_names,
        project_prefix=project_prefix,
        max_name_length=max_name_length,
        on_name_collision=on_name_collision,
        with_metadata=with_metadata,
        strict_foreign=strict_foreign,
    )
