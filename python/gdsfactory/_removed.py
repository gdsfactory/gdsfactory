"""Names gdsfactory10 deliberately dropped, and the migration error they raise.

A removed name is a *location*, not a deletion: the name
is recorded here once, and the module that used to hold it — or a namespace
stub like :mod:`gdsfactory.kcl` — exposes a PEP 562 ``__getattr__`` that consults
:func:`module_getattr`.

The error is an :class:`ImportError`, deliberately not an ``AttributeError``:
the import machinery converts ``AttributeError`` into a generic
``ImportError`` and would throw the message away. The consequence is that
``module.name`` and ``from module import name`` both show the message, while
``hasattr``/``getattr(..., default)`` on a removed name raise.
"""

from __future__ import annotations

from typing import Any

__all__ = ["MigrationError", "lookup", "module_getattr", "registry", "removed"]

from gdsfactory._gdsf import MigrationError

# `MigrationError` (an `ImportError`) is defined in the extension, so the
# extension raises it without importing the package.
#

_REMOVED: dict[tuple[str, str], str] = {}


def removed(module: str, name: str, message: str) -> None:
    """Record that ``module.name`` is gone and why, with its replacement."""
    _REMOVED[(module, name)] = message


def lookup(module: str, name: str) -> str | None:
    """The migration message for ``module.name``, if it was removed."""
    return _REMOVED.get((module, name))


def registry() -> dict[tuple[str, str], str]:
    """Every removed name, keyed by ``(module, name)``."""
    return dict(_REMOVED)


def module_getattr(module: str, name: str) -> Any:
    """A module's ``__getattr__``: raise the migration error for a removed
    name, an ordinary ``AttributeError`` for anything else."""
    message = _REMOVED.get((module, name))
    if message is None:
        raise AttributeError(f"module {module!r} has no attribute {name!r}")
    raise MigrationError(f"{module}.{name} was removed: {message}")
