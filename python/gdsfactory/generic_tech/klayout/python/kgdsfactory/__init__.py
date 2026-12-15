"""gdsfactory10's mirror of gdsfactory9's ``generic_tech/klayout/python/kgdsfactory/__init__.py``.

The ``set_shortcuts`` helper is a removed name (gdsfactory10 does not run KLayout), so
this package is empty.
"""

from __future__ import annotations

from typing import Any

from gdsfactory._removed import module_getattr


def __getattr__(name: str) -> Any:
    return module_getattr(__name__, name)


__all__ = []
