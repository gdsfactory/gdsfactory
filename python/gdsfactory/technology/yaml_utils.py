"""gdsfactory10's mirror of gdsfactory9's ``technology/yaml_utils.py``.

gdsfactory9's YAML representers need PyYAML. gdsfactory10's mirror modules depend on
numpy alone (point 4), so pyyaml is not imported; the Rust
layer-stack crate owns the YAML, and these names are removed.
"""

from __future__ import annotations

from typing import Any

from gdsfactory._removed import module_getattr, removed

__all__ = [
    "TechnologyDumper",
    "add_color_yaml_representer",
    "add_multiline_str_yaml_representer",
    "add_tuple_yaml_representer",
]

_MESSAGE = (
    "gdsfactory10 does not carry Python YAML; the Rust layer-stack crate owns the YAML "
    ""
)

removed("gdsfactory.technology.yaml_utils", "TechnologyDumper", _MESSAGE)
removed("gdsfactory.technology.yaml_utils", "add_color_yaml_representer", _MESSAGE)
removed("gdsfactory.technology.yaml_utils", "add_multiline_str_yaml_representer", _MESSAGE)
removed("gdsfactory.technology.yaml_utils", "add_tuple_yaml_representer", _MESSAGE)


def __getattr__(name: str) -> Any:
    return module_getattr(__name__, name)
