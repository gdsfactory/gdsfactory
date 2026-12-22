"""Containers component factories."""

from __future__ import annotations

from typing import TYPE_CHECKING

from gdsfactory._lazy import _lazy_getattr, _lazy_package

if TYPE_CHECKING:
    from gdsfactory._cell import _Cell

    from . import array_component as array_component
    from . import extension as extension
    from .component_sequence import SequenceGenerator as SequenceGenerator
    from .component_sequence import parse_component_name as parse_component_name
    from .extension import line as line
    from .extension import move_polar_rad_copy as move_polar_rad_copy

    def __getattr__(name: str) -> _Cell[...]: ...


_MODULES = (
    "array_component",
    "extension",
)

# fmt: off
_EXPORTS = {
    "add_fiber_array_optical_south_electrical_north": "add_fiber_array_optical_south_electrical_north",
    "add_termination": "add_termination",
    "add_trenches": "add_trenches",
    "add_trenches90": "add_trenches",
    "array": "array_component",
    "array_hexagonal": "array_hexagonal",
    "component_sequence": "component_sequence",
    "SequenceGenerator": "component_sequence",
    "parse_component_name": "component_sequence",
    "array_polar": "array_polar",
    "copy_layers": "copy_layers",
    "extend_ports": "extension",
    "extend_ports_list": "extend_ports_list",
    "line": "extension",
    "move_polar_rad_copy": "extension",
    "pack_doe_grid": "pack_doe",
    "splitter_chain": "splitter_chain",
    "splitter_tree": "splitter_tree",
    "switch_tree": "splitter_tree",
}
# fmt: on

if not TYPE_CHECKING:

    @_lazy_package
    def __getattr__(name: str) -> object:
        return _lazy_getattr(__name__, globals(), _EXPORTS, _MODULES, name)


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_EXPORTS) | set(_MODULES))


__all__ = [*_EXPORTS]
