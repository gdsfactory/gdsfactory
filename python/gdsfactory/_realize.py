"""Realizing a definition for a host application, and store maintenance."""

from __future__ import annotations

import importlib
import importlib.machinery
import importlib.util
import inspect
import os
import pathlib
import sys
from collections.abc import Callable
from typing import TYPE_CHECKING

from gdsfactory._fingerprints import _refresh_project
from gdsfactory._gdsf import CrossSection, leaf_of, module_of
from gdsfactory._materializer import ConfiguredMaterializer
from gdsfactory._session import _build_scope, _flush, _store, open_store

if TYPE_CHECKING:
    from collections.abc import Sequence


def _accepted[T](function: Callable[..., object], params: dict[str, T]) -> dict[str, T]:
    """The parameters `function` declares; extra keys are another consumer's. A `**kwargs` cell keeps every key."""
    try:
        signature = inspect.signature(function)
    except (TypeError, ValueError):
        return params
    if any(
        parameter.kind is inspect.Parameter.VAR_KEYWORD
        for parameter in signature.parameters.values()
    ):
        return params
    return {
        name: value for name, value in params.items() if name in signature.parameters
    }


def _prepare_project(root: str) -> None:
    """Make source-only projects importable before selecting a technology."""
    absolute = os.path.abspath(root)
    for directory in (os.path.join(absolute, "src"), absolute):
        if os.path.isdir(directory) and not any(
            isinstance(entry, str)
            and os.path.normcase(os.path.abspath(entry))
            == os.path.normcase(directory)
            for entry in sys.path
        ):
            sys.path.insert(0, directory)
    _refresh_project(absolute)


def realize(
    root: str,
    store: str,
    definition: str,
    params: dict,
    *,
    library: str | None = None,
) -> str:
    """Realize one definition into a store and return its result name.

    `definition` is a `module.qualname`; `params` the factory's arguments as a
    dict. `root` is put on `sys.path` and the project refreshed, then the
    module is imported and the factory called inside one `gdsfactory.build()`, so the
    whole realize is one write. When `library` is given, the
    build enters that library's tech context. Returns the
    cell name for a `@cell`, a cross-section factory's qualified name, or a
    materializer's definition. This is the
    open SDK operation the command line's `realize` wraps.
    """
    _prepare_project(root)
    module_name, attr = module_of(definition), leaf_of(definition)
    if not module_name:
        raise ValueError(f"definition {definition!r} has no module path")
    # Resolve from the target before opening (or resetting) the destination.
    # A packaged dependency may be outside the host's project catalog.
    with _build_scope(module_name, library=library, destination=store):
        module = importlib.import_module(module_name)
        function = getattr(module, attr, None)
        if function is None:
            raise AttributeError(f"{module_name!r} has no {attr!r}")
        from gdsfactory._resolve import _rehydrate

        target = function.configure if hasattr(function, "configure") else function
        params = {
            name: _rehydrate(value) for name, value in _accepted(target, params).items()
        }
        if hasattr(function, "configure"):
            # A materializer's factory face is `.configure`, not a call.
            #
            result = function.configure(**params)
        else:
            result = function(**params)
    # Declarations a hit left pending are written now: an interpreter that does
    # not exit (Pyodide) never reaches the exit-time flush.
    _flush()
    if isinstance(result, CrossSection):
        return result.name
    if isinstance(result, ConfiguredMaterializer):
        return result.reference["definition"]
    return result.cell_name()


def cleanup(store: str, keep: Sequence[int] | None = None) -> tuple[int, int, int]:
    """Remove artifacts no current result reaches from a store.

    The roots are the artifacts current for every factory's latest revision
    plus `keep`; everything they consumed is kept, transitively. Returns `(artifacts, cells, revisions)` removed; raises
    `RuntimeError` while a build holds the store's lock.
    """
    open_store(store)
    return _store().cleanup(list(keep or []))


def compact(store: str, destination: str) -> tuple[int, int]:
    """Write a compacted copy of a store; return both sizes in KiB.

    LMDB never shrinks its file, so a cleanup's freed pages are reclaimed by
    copying. Raises `ValueError` when `store` is not
    a store, `destination` exists, or the copy would land inside the store.
    """
    if not os.path.isdir(store):
        raise ValueError(f"{store} is not a store")
    if os.path.exists(destination):
        raise ValueError(f"{destination} exists; give a new directory")
    if os.path.normcase(os.path.abspath(destination)).startswith(
        os.path.normcase(os.path.abspath(store)) + os.sep
    ):
        raise ValueError("the copy cannot go inside the store")
    open_store(store)
    _store().compact_to(destination)

    def size(path: str | pathlib.Path) -> int:
        return sum(
            os.path.getsize(os.path.join(path, name)) for name in os.listdir(path)
        )

    return (size(store) // 1024, size(destination) // 1024)
