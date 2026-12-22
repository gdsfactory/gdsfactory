"""Tapers component factories."""

from __future__ import annotations

from typing import TYPE_CHECKING

from gdsfactory._lazy import _lazy_getattr, _lazy_package

if TYPE_CHECKING:
    from .ramp import ramp as ramp
    from .taper import taper as taper
    from .taper import taper_electrical as taper_electrical
    from .taper import taper_nc_sc as taper_nc_sc
    from .taper import taper_sc_nc as taper_sc_nc
    from .taper import taper_strip_to_ridge as taper_strip_to_ridge
    from .taper import taper_strip_to_ridge_trenches as taper_strip_to_ridge_trenches
    from .taper import taper_strip_to_slab150 as taper_strip_to_slab150
    from .taper import taper_terminator as taper_terminator
    from .taper_adiabatic import taper_adiabatic as taper_adiabatic
    from .taper_cross_section import taper_cross_section as taper_cross_section
    from .taper_cross_section import (
        taper_cross_section_linear as taper_cross_section_linear,
    )
    from .taper_cross_section import (
        taper_cross_section_parabolic as taper_cross_section_parabolic,
    )
    from .taper_cross_section import (
        taper_cross_section_sine as taper_cross_section_sine,
    )
    from .taper_from_csv import taper_0p5_to_3_l36 as taper_0p5_to_3_l36
    from .taper_from_csv import taper_from_csv as taper_from_csv
    from .taper_from_csv import taper_w10_l100 as taper_w10_l100
    from .taper_from_csv import taper_w10_l150 as taper_w10_l150
    from .taper_from_csv import taper_w10_l200 as taper_w10_l200
    from .taper_from_csv import taper_w11_l200 as taper_w11_l200
    from .taper_from_csv import taper_w12_l200 as taper_w12_l200
    from .taper_hecken import taper_hecken as taper_hecken
    from .taper_meander import taper_meander as taper_meander
    from .taper_meander import taper_meander_arc as taper_meander_arc
    from .taper_meander import taper_meander_section as taper_meander_section
    from .taper_parabolic import taper_parabolic as taper_parabolic

    def __getattr__(name: str) -> object: ...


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
