"""Containers component factories."""

from __future__ import annotations

from typing import TYPE_CHECKING

from gdsfactory._lazy import _lazy_getattr, _lazy_package

if TYPE_CHECKING:
    from .add_fiber_array_optical_south_electrical_north import (
        add_fiber_array_optical_south_electrical_north as add_fiber_array_optical_south_electrical_north,
    )
    from .add_termination import add_termination as add_termination
    from .add_trenches import add_trenches as add_trenches
    from .add_trenches import add_trenches90 as add_trenches90
    from .array_component import array as array
    from .array_hexagonal import array_hexagonal as array_hexagonal
    from .array_polar import array_polar as array_polar
    from .copy_layers import copy_layers as copy_layers
    from .extend_ports_list import extend_ports_list as extend_ports_list
    from .extension import extend_ports as extend_ports
    from .extension import line as line
    from .extension import move_polar_rad_copy as move_polar_rad_copy
    from .pack_doe import pack_doe_grid as pack_doe_grid
    from .splitter_chain import splitter_chain as splitter_chain
    from .splitter_tree import splitter_tree as splitter_tree
    from .splitter_tree import switch_tree as switch_tree

    def __getattr__(name: str) -> object: ...


_MODULES = ()

# fmt: off
_EXPORTS = {
    "add_fiber_array_optical_south_electrical_north": "add_fiber_array_optical_south_electrical_north",
    "add_termination": "add_termination",
    "add_trenches": "add_trenches",
    "add_trenches90": "add_trenches",
    "array": "array_component",
    "array_hexagonal": "array_hexagonal",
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
