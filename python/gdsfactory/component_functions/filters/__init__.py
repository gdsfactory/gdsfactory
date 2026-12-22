"""Filters component factories."""

from __future__ import annotations

from typing import TYPE_CHECKING

from gdsfactory._lazy import _lazy_getattr, _lazy_package

if TYPE_CHECKING:
    from .awg import awg as awg
    from .awg import free_propagation_region as free_propagation_region
    from .awg import free_propagation_region_input as free_propagation_region_input
    from .awg import free_propagation_region_output as free_propagation_region_output
    from .dbr import dbr as dbr
    from .dbr import dbr_cell as dbr_cell
    from .dbr_tapered import dbr_tapered as dbr_tapered
    from .fiber import fiber as fiber
    from .fiber_array import fiber_array as fiber_array
    from .loop_mirror import loop_mirror as loop_mirror
    from .mode_converter import mode_converter as mode_converter
    from .polarization_splitter_rotator import (
        polarization_splitter_rotator as polarization_splitter_rotator,
    )
    from .polarization_splitter_rotator import (
        polarization_splitter_rotator_bend as polarization_splitter_rotator_bend,
    )
    from .terminator import terminator as terminator
    from .terminator_spiral import terminator_spiral as terminator_spiral

    def __getattr__(name: str) -> object: ...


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
