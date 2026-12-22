"""Filters component factories."""

from __future__ import annotations

from typing import TYPE_CHECKING

from gdsfactory._lazy import _lazy_getattr, _lazy_package

if TYPE_CHECKING:
    from gdsfactory._cell import _Cell

    def __getattr__(name: str) -> _Cell[...]: ...


_MODULES = ()

# fmt: off
_EXPORTS = {
    "awg": "awg",
    "dbr": "dbr",
    "dbr_cell": "dbr",
    "dbr_tapered": "dbr_tapered",
    "fiber": "fiber",
    "fiber_array": "fiber_array",
    "free_propagation_region": "awg",
    "free_propagation_region_input": "awg",
    "free_propagation_region_output": "awg",
    "loop_mirror": "loop_mirror",
    "mode_converter": "mode_converter",
    "polarization_splitter_rotator": "polarization_splitter_rotator",
    "polarization_splitter_rotator_bend": "polarization_splitter_rotator",
    "terminator": "terminator",
    "terminator_spiral": "terminator_spiral",
}
# fmt: on

if not TYPE_CHECKING:

    @_lazy_package
    def __getattr__(name: str) -> object:
        return _lazy_getattr(__name__, globals(), _EXPORTS, _MODULES, name)


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_EXPORTS) | set(_MODULES))


__all__ = [*_EXPORTS]
