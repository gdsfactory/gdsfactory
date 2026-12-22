"""Waveguides component factories."""

from __future__ import annotations

from typing import TYPE_CHECKING

from gdsfactory._lazy import _lazy_getattr, _lazy_package

if TYPE_CHECKING:
    from gdsfactory._cell import _Cell

    def __getattr__(name: str) -> _Cell[...]: ...


_MODULES = ()

# fmt: off
_EXPORTS = {
    "crossing": "crossing_waveguide",
    "crossing45": "crossing_waveguide",
    "crossing_arm": "crossing_waveguide",
    "crossing_etched": "crossing_waveguide",
    "crossing_linear_taper": "crossing_waveguide",
    "straight": "straight",
    "straight_all_angle": "straight",
    "straight_array": "straight",
    "straight_heater_doped_rib": "straight_heater_doped",
    "straight_heater_doped_strip": "straight_heater_doped",
    "straight_heater_meander": "straight_heater_meander",
    "straight_heater_meander_doped": "straight_heater_meander_doped",
    "straight_heater_metal": "straight_heater_metal",
    "straight_heater_metal_90_90": "straight_heater_metal",
    "straight_heater_metal_simple": "straight_heater_metal",
    "straight_heater_metal_undercut": "straight_heater_metal",
    "straight_heater_metal_undercut_90_90": "straight_heater_metal",
    "straight_piecewise": "straight_piecewise",
    "straight_pin": "straight_pin",
    "straight_pin_slot": "straight_pin_slot",
    "straight_pn": "straight_pin",
    "straight_pn_slot": "straight_pin_slot",
    "wire_corner": "wire",
    "wire_corner45": "wire",
    "wire_corner45_straight": "wire",
    "wire_corner_sections": "wire",
    "wire_straight": "straight",
}
# fmt: on

if not TYPE_CHECKING:

    @_lazy_package
    def __getattr__(name: str) -> object:
        return _lazy_getattr(__name__, globals(), _EXPORTS, _MODULES, name)


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_EXPORTS) | set(_MODULES))


__all__ = [*_EXPORTS]
