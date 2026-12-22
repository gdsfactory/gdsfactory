"""Rings component factories."""

from __future__ import annotations

from typing import TYPE_CHECKING

from gdsfactory._lazy import _lazy_getattr, _lazy_package

if TYPE_CHECKING:
    from gdsfactory._cell import _Cell

    def __getattr__(name: str) -> _Cell[...]: ...


_MODULES = ()

# fmt: off
_EXPORTS = {
    "_pn_ring": "ring_pn",
    "_pn_ring_double": "ring_pn",
    "_ring_arc": "ring_pn",
    "coupler_bend": "ring_single_bend_coupler",
    "coupler_ring_bend": "ring_single_bend_coupler",
    "disk": "disk",
    "disk_heater": "disk",
    "ring": "ring",
    "ring_asymmetric": "ring_crow",
    "ring_crow": "ring_crow",
    "ring_crow_couplers": "ring_crow_couplers",
    "ring_double": "ring_double",
    "ring_double_bend_coupler": "ring_double_bend_coupler",
    "ring_double_heater": "ring_heater",
    "ring_double_pn": "ring_pn",
    "ring_single": "ring_single",
    "ring_single_array": "ring_single_array",
    "ring_single_bend_coupler": "ring_single_bend_coupler",
    "ring_single_dut": "ring_single_dut",
    "ring_single_heater": "ring_heater",
    "ring_single_pn": "ring_pn",
}
# fmt: on

if not TYPE_CHECKING:

    @_lazy_package
    def __getattr__(name: str) -> object:
        return _lazy_getattr(__name__, globals(), _EXPORTS, _MODULES, name)


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_EXPORTS) | set(_MODULES))


__all__ = [*_EXPORTS]
