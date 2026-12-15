"""gdsfactory10's mirror of gdsfactory9's ``get_factories.py``.

A gdsfactory10 cell is a function whose `cell_name` the process's factory registry
holds (`_gdsf.factory`, what the store resolves every call through); gdsfactory9's
`is_gf_cell`/`is_gf_vcell` flags are not carried, and `vcell` is `cell`;
gdsfactory9's kfactory-virtual-factory and `ComponentAllAngle` branches do not
apply, and a return annotation ending in `Component` is also recognized.
"""

from __future__ import annotations

import contextlib
import functools
from collections.abc import Callable
from inspect import getmembers, isfunction, signature
from types import ModuleType
from typing import TYPE_CHECKING, Annotated, Iterable

from gdsfactory import _gdsf
from gdsfactory._gdsf import Component
from gdsfactory._migration import MirrorTypeDivergence, mirrors

if TYPE_CHECKING:
    import collections.abc
    from typing import Callable

    import gdsfactory as gf
    from gdsfactory.typings import ComponentFactory


__all__ = ["get_cells", "get_cells_from_dict", "is_cell"]


def _is_registered_cell(func: collections.abc.Callable[..., gf.Component]) -> bool:
    """Whether `func` is a `@cell` the factory registry knows by its name."""
    name = getattr(func, "cell_name", None)
    return isinstance(name, str) and _gdsf.factory(name, "cell") is not None


@mirrors("gdsfactory.get_factories.is_cell")
def is_cell(
    func: collections.abc.Callable[..., gf.Component],
    ignore_non_decorated: bool = False,
    ignore_underscored: bool = True,
    ignore_partials: bool = False,
    name: str = "",
) -> bool:
    """Whether a function is a gdsfactory10 cell, as gdsfactory9's ``is_cell``.

    Args:
        func: The function to check.
        ignore_non_decorated: only include functions that are decorated with gf.cell.
        ignore_underscored: only include functions that do not start with '_'.
        ignore_partials: only include functions, not partials.
        name: The name of the function.

    Returns:
        True if the condition holds, False otherwise.

    Example:
        ```gdsf
        import gdsfactory as gf
        from gdsfactory.get_factories import is_cell

        (is_cell(gf.components.straight), is_cell(len))
        ```
    """
    try:
        if not callable(func):
            return False
        if not ignore_partials and isinstance(func, functools.partial):
            return is_cell(
                func.func,
                ignore_non_decorated=ignore_non_decorated,
                ignore_underscored=ignore_underscored,
                ignore_partials=ignore_partials,
                name=name,
            )
        if not name:
            name = getattr(func, "__name__", "")
        if ignore_underscored and name.startswith("_"):
            return False
        if _is_registered_cell(func):
            return True
        if not ignore_non_decorated:
            annotation = getattr(func, "__annotations__", {}).get("return")
            if annotation is Component or (
                isinstance(annotation, str) and annotation.endswith("Component")
            ):
                return True
    except Exception:
        pass
    return False


@mirrors(
    "gdsfactory.get_factories.get_cells",
    type_divergence={
        "return": "gdsfactory10 returns dict[str, ComponentFactory] (no separate ComponentAllAngleFactory)",
    },
)
def get_cells(
    modules: ModuleType | Iterable[ModuleType],
    ignore_non_decorated: bool = False,
    ignore_underscored: bool = True,
    ignore_partials: bool = False,
) -> Annotated[
    dict[str, ComponentFactory],
    MirrorTypeDivergence(
        "gdsfactory10 returns dict[str, ComponentFactory] (no separate ComponentAllAngleFactory)"
    ),
]:
    """The cell functions in a module or modules, as gdsfactory9's.

    Args:
        modules: A module or an iterable of modules.
        ignore_non_decorated: only include functions that are decorated with gf.cell.
        ignore_underscored: only include functions that do not start with '_'.
        ignore_partials: only include functions, not partials.

    Returns:
        [type_divergence: gdsfactory10 returns dict[str, ComponentFactory] (no separate ComponentAllAngleFactory)] Result of type `dict[str, ComponentFactory]`.

    Example:
        ```gdsf
        import gdsfactory as gf
        from gdsfactory.get_factories import get_cells

        len(get_cells([gf.components]))
        ```
    """
    modules = modules if isinstance(modules, Iterable) else [modules]
    cells = {}
    for module in modules:
        cells.update(
            {
                name: member
                for name, member in getmembers(module)
                if is_cell(
                    member,
                    ignore_non_decorated=ignore_non_decorated,
                    ignore_underscored=ignore_underscored,
                    ignore_partials=ignore_partials,
                    name=name,
                )
            }
        )
    return cells


@mirrors("gdsfactory.get_factories.get_cells_from_dict")
def get_cells_from_dict(
    cells: dict[str, Callable[..., gf.Component]],
) -> dict[str, Callable[..., Component]]:
    """The valid cell functions in a dict, as gdsfactory9's.

    Args:
        cells: A dictionary of cells.

    Returns:
        A dictionary of valid component functions.

    Example:
        ```gdsf
        import gdsfactory as gf
        from gdsfactory.get_factories import get_cells_from_dict

        def custom_wg() -> gf.Component:
            return gf.components.straight()

        list(get_cells_from_dict({"custom_wg": custom_wg, "other": 42}))
        ```
    """
    valid_cells = {}
    for name, member in cells.items():
        if name.startswith("_") or not (
            callable(member)
            and (isfunction(member) or isinstance(member, functools.partial))
        ):
            continue
        with contextlib.suppress(ValueError):
            func = member.func if isinstance(member, functools.partial) else member
            annotation = signature(func).return_annotation
            if annotation is Component or (
                isinstance(annotation, str) and annotation.endswith("Component")
            ):
                valid_cells[name] = member
    return valid_cells
