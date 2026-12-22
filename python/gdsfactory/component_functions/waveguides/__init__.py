"""Waveguides component factories."""

from __future__ import annotations

from typing import TYPE_CHECKING

from gdsfactory._lazy import _lazy_getattr, _lazy_package

if TYPE_CHECKING:
    from .crossing_waveguide import crossing as crossing
    from .crossing_waveguide import crossing45 as crossing45
    from .crossing_waveguide import crossing_arm as crossing_arm
    from .crossing_waveguide import crossing_etched as crossing_etched
    from .crossing_waveguide import crossing_linear_taper as crossing_linear_taper
    from .straight import straight as straight
    from .straight import straight_all_angle as straight_all_angle
    from .straight import straight_array as straight_array
    from .straight import wire_straight as wire_straight
    from .straight_heater_doped import (
        straight_heater_doped_rib as straight_heater_doped_rib,
    )
    from .straight_heater_doped import (
        straight_heater_doped_strip as straight_heater_doped_strip,
    )
    from .straight_heater_meander import (
        straight_heater_meander as straight_heater_meander,
    )
    from .straight_heater_meander_doped import (
        straight_heater_meander_doped as straight_heater_meander_doped,
    )
    from .straight_heater_metal import straight_heater_metal as straight_heater_metal
    from .straight_heater_metal import (
        straight_heater_metal_90_90 as straight_heater_metal_90_90,
    )
    from .straight_heater_metal import (
        straight_heater_metal_simple as straight_heater_metal_simple,
    )
    from .straight_heater_metal import (
        straight_heater_metal_undercut as straight_heater_metal_undercut,
    )
    from .straight_heater_metal import (
        straight_heater_metal_undercut_90_90 as straight_heater_metal_undercut_90_90,
    )
    from .straight_piecewise import straight_piecewise as straight_piecewise
    from .straight_pin import straight_pin as straight_pin
    from .straight_pin import straight_pn as straight_pn
    from .straight_pin_slot import straight_pin_slot as straight_pin_slot
    from .straight_pin_slot import straight_pn_slot as straight_pn_slot
    from .wire import wire_corner as wire_corner
    from .wire import wire_corner45 as wire_corner45
    from .wire import wire_corner45_straight as wire_corner45_straight
    from .wire import wire_corner_sections as wire_corner_sections

    def __getattr__(name: str) -> object: ...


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
