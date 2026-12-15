"""gdsfactory10's mirror of gdsfactory9's ``read/from_yaml_gen.py``.

YAML-to-code generation needs PyYAML (not a dependency), so
the name is removed.
"""

from __future__ import annotations

from typing import Any

from gdsfactory._removed import module_getattr, removed

__all__ = ["from_yaml_to_code"]

removed(
    "gdsfactory.read.from_yaml_gen",
    "from_yaml_to_code",
    "YAML-to-code generation needs PyYAML, which gdsfactory10 does not carry",
)


def __getattr__(name: str) -> Any:
    return module_getattr(__name__, name)
