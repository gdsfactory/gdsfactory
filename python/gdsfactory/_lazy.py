"""Lazy re-export resolution shared by the component and component_functions packages."""

from __future__ import annotations

import importlib
import sys
from collections.abc import Callable, Mapping, MutableMapping
from types import ModuleType


class _LazyModule(ModuleType):
    """A package whose exports win over a same-named submodule.

    Importing a leaf module binds the module itself on its parent package.
    When that name is also an export, resolve the export instead.
    """

    def __getattribute__(self, name: str) -> object:
        namespace = ModuleType.__getattribute__(self, "__dict__")
        exports = namespace.get("_EXPORTS")
        if isinstance(exports, dict) and name in exports:
            value = namespace.get(name)
            if isinstance(value, ModuleType):
                return _lazy_getattr(
                    ModuleType.__getattribute__(self, "__name__"),
                    namespace,
                    exports,
                    (),
                    name,
                )
        return super().__getattribute__(name)


def _lazy_package(
    resolver: Callable[[str], object],
) -> Callable[[str], object]:
    """Install `_LazyModule` on the package defining `resolver`."""
    module = sys.modules[resolver.__module__]
    module.__class__ = _LazyModule
    return resolver


def _lazy_getattr(
    package: str,
    namespace: MutableMapping[str, object],
    exports: Mapping[str, str],
    modules: tuple[str, ...],
    name: str,
) -> object:
    """Import the module declaring `name`, cache the binding and return it.

    `exports` maps each exported name to its leaf module, relative to
    `package`, or to a full `gdsfactory.` path for a helper living elsewhere.
    `modules` names submodules the package re-exports as modules.
    """
    if name in modules:
        value: object = importlib.import_module(f"{package}.{name}")
    else:
        target = exports.get(name)
        if target is None:
            raise AttributeError(f"module {package!r} has no attribute {name!r}")
        path = target if target.startswith("gdsfactory.") else f"{package}.{target}"
        value = getattr(importlib.import_module(path), name)
    namespace[name] = value
    return value
