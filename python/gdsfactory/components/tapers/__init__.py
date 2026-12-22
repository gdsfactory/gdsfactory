"""Tapers component factories."""

from __future__ import annotations

from typing import TYPE_CHECKING

from gdsfactory._lazy import _lazy_getattr, _lazy_package

if TYPE_CHECKING:
    from gdsfactory._cell import _Cell

    def __getattr__(name: str) -> _Cell[...]: ...


_MODULES = ()

# fmt: off
_EXPORTS = {
    "ramp": "ramp",
    "taper": "taper",
    "taper_0p5_to_3_l36": "taper_from_csv",
    "taper_adiabatic": "taper_adiabatic",
    "taper_cross_section": "taper_cross_section",
    "taper_cross_section_linear": "taper_cross_section",
    "taper_cross_section_parabolic": "taper_cross_section",
    "taper_cross_section_sine": "taper_cross_section",
    "taper_electrical": "taper",
    "taper_from_csv": "taper_from_csv",
    "taper_hecken": "taper_hecken",
    "taper_meander": "taper_meander",
    "taper_meander_arc": "taper_meander",
    "taper_meander_section": "taper_meander",
    "taper_nc_sc": "taper",
    "taper_parabolic": "taper_parabolic",
    "taper_sc_nc": "taper",
    "taper_strip_to_ridge": "taper",
    "taper_strip_to_ridge_trenches": "taper",
    "taper_strip_to_slab150": "taper",
    "taper_terminator": "taper",
    "taper_w10_l100": "taper_from_csv",
    "taper_w10_l150": "taper_from_csv",
    "taper_w10_l200": "taper_from_csv",
    "taper_w11_l200": "taper_from_csv",
    "taper_w12_l200": "taper_from_csv",
}
# fmt: on

if not TYPE_CHECKING:

    @_lazy_package
    def __getattr__(name: str) -> object:
        return _lazy_getattr(__name__, globals(), _EXPORTS, _MODULES, name)


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_EXPORTS) | set(_MODULES))


__all__ = [*_EXPORTS]
