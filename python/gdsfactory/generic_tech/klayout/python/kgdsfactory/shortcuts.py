"""gdsfactory10's mirror of the KLayout DRC/LVS runner in ``generic_tech.klayout.python.kgdsfactory.shortcuts``.

gdsfactory10 does not depend on KLayout, so these names are removed: reaching one raises
``MigrationError``. Run DRC/LVS in KLayout itself.
"""

from __future__ import annotations

from typing import Any

from gdsfactory._removed import module_getattr, removed

removed(
    "gdsfactory.generic_tech.klayout.python.kgdsfactory.shortcuts",
    "set_shortcuts",
    "gdsfactory10 does not run KLayout DRC/LVS; run it in KLayout itself",
)


def __getattr__(name: str) -> Any:
    return module_getattr(__name__, name)


__all__ = []
