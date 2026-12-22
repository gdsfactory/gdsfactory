"""Rings component factories."""

from __future__ import annotations

from typing import TYPE_CHECKING

from gdsfactory._lazy import _lazy_getattr, _lazy_package

if TYPE_CHECKING:
    from .disk import disk as disk
    from .disk import disk_heater as disk_heater
    from .ring import ring as ring
    from .ring_crow import ring_asymmetric as ring_asymmetric
    from .ring_crow import ring_crow as ring_crow
    from .ring_crow_couplers import ring_crow_couplers as ring_crow_couplers
    from .ring_double import ring_double as ring_double
    from .ring_double_bend_coupler import (
        ring_double_bend_coupler as ring_double_bend_coupler,
    )
    from .ring_heater import ring_double_heater as ring_double_heater
    from .ring_heater import ring_single_heater as ring_single_heater
    from .ring_pn import _pn_ring as _pn_ring
    from .ring_pn import _pn_ring_double as _pn_ring_double
    from .ring_pn import _ring_arc as _ring_arc
    from .ring_pn import ring_double_pn as ring_double_pn
    from .ring_pn import ring_single_pn as ring_single_pn
    from .ring_single import ring_single as ring_single
    from .ring_single_array import ring_single_array as ring_single_array
    from .ring_single_bend_coupler import coupler_bend as coupler_bend
    from .ring_single_bend_coupler import coupler_ring_bend as coupler_ring_bend
    from .ring_single_bend_coupler import (
        ring_single_bend_coupler as ring_single_bend_coupler,
    )
    from .ring_single_dut import ring_single_dut as ring_single_dut

    def __getattr__(name: str) -> object: ...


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
