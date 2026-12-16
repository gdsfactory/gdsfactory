"""The demo suite: every `@gdsfactory.cell` in the `demo` package, by qualified name.

Shared by `scripts/build.py` and the buildability test, so "the demo suite" has
one definition (a new cell is picked up without editing either).
"""

from __future__ import annotations

import importlib
import inspect
import pkgutil
from collections.abc import Callable
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import gdsfactory as gf


def _has_required_arguments(function: Callable[..., gf.Component]) -> bool:
    """Whether `function` cannot be called with no settings.

    The suite builds every cell with no arguments, so a cell that **requires**
    one (gdsfactory's `component_sequence(sequence, symbol_to_component)`)
    cannot build standalone however it is named, and is skipped.
    """
    return any(
        parameter.default is inspect.Parameter.empty
        and parameter.kind
        in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        )
        for parameter in inspect.signature(function).parameters.values()
    )


def cells() -> dict:
    """Every `@gdsfactory.cell` in the `demo` package, keyed by qualified name.

    A cell's wrapper carries its qualified name; a cross-section factory's
    carries `cross_section_name` instead. A leading underscore marks an
    implementation detail (a helper with required arguments), not a demo cell to
    build standalone.
    """
    import demo

    found = {}
    for module_info in pkgutil.walk_packages(demo.__path__, prefix="demo."):
        module = importlib.import_module(module_info.name)
        for value in list(vars(module).values()):
            if getattr(value, "__module__", None) != module.__name__:
                continue
            if not hasattr(value, "cell_name"):
                continue
            if value.cell_name.rsplit(".", 1)[-1].startswith("_"):
                continue
            if _has_required_arguments(value):
                continue
            found[value.cell_name] = value
    return dict(sorted(found.items()))
