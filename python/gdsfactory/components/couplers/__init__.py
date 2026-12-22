"""Couplers component factories."""

from __future__ import annotations

from typing import TYPE_CHECKING

from gdsfactory._lazy import _lazy_getattr, _lazy_package

if TYPE_CHECKING:
    from gdsfactory._cell import _Cell

    def __getattr__(name: str) -> _Cell[...]: ...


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
