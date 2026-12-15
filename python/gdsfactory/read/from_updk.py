"""gdsfactory10's mirror of gdsfactory9's ``read/from_updk.py``.

gdsfactory10's importer is the Rust `.pic.yml` path (`gdsfactory.read.from_yaml`); the uPDK
(OpenEPDA) importer is not carried, so its name is removed.
"""

from __future__ import annotations

from typing import Any

from gdsfactory._removed import module_getattr, removed

__all__ = ["from_updk"]

removed(
    "gdsfactory.read.from_updk",
    "from_updk",
    "gdsfactory10's importer is the Rust `.pic.yml` path (gdsfactory.read.from_yaml); the "
    "uPDK (OpenEPDA) importer is not carried",
)


def __getattr__(name: str) -> Any:
    return module_getattr(__name__, name)
