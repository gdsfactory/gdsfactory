"""Couplers component factories."""

from __future__ import annotations

from typing import TYPE_CHECKING

from gdsfactory._lazy import _lazy_getattr, _lazy_package

if TYPE_CHECKING:
    from .coupler import coupler as coupler
    from .coupler import coupler_straight as coupler_straight
    from .coupler import coupler_symmetric as coupler_symmetric
    from .coupler90 import coupler90 as coupler90
    from .coupler90 import coupler90circular as coupler90circular
    from .coupler90bend import coupler90bend as coupler90bend
    from .coupler_adiabatic import coupler_adiabatic as coupler_adiabatic
    from .coupler_asymmetric import coupler_asymmetric as coupler_asymmetric
    from .coupler_bent import coupler_bent as coupler_bent
    from .coupler_bent import coupler_bent_half as coupler_bent_half
    from .coupler_broadband import coupler_broadband as coupler_broadband
    from .coupler_full import coupler_full as coupler_full
    from .coupler_pulley import coupler_pulley as coupler_pulley
    from .coupler_ring import coupler_ring as coupler_ring
    from .coupler_straight_asymmetric import (
        coupler_straight_asymmetric as coupler_straight_asymmetric,
    )

    def __getattr__(name: str) -> object: ...


_MODULES = ()

# fmt: off
_EXPORTS = {
    "coupler": "coupler",
    "coupler90": "coupler90",
    "coupler90bend": "coupler90bend",
    "coupler90circular": "coupler90",
    "coupler_adiabatic": "coupler_adiabatic",
    "coupler_asymmetric": "coupler_asymmetric",
    "coupler_bent": "coupler_bent",
    "coupler_bent_half": "coupler_bent",
    "coupler_broadband": "coupler_broadband",
    "coupler_full": "coupler_full",
    "coupler_pulley": "coupler_pulley",
    "coupler_ring": "coupler_ring",
    "coupler_straight": "coupler",
    "coupler_straight_asymmetric": "coupler_straight_asymmetric",
    "coupler_symmetric": "coupler",
}
# fmt: on

if not TYPE_CHECKING:

    @_lazy_package
    def __getattr__(name: str) -> object:
        return _lazy_getattr(__name__, globals(), _EXPORTS, _MODULES, name)


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_EXPORTS) | set(_MODULES))


__all__ = [*_EXPORTS]
