"""Grating couplers component factories."""

from __future__ import annotations

from typing import TYPE_CHECKING

from gdsfactory._lazy import _lazy_getattr, _lazy_package

if TYPE_CHECKING:
    from gdsfactory._cell import _Cell

    from . import functions as functions

    def __getattr__(name: str) -> _Cell[...]: ...


_MODULES = ("functions",)

# fmt: off
_EXPORTS = {
    "grating_coupler_array": "grating_coupler_array",
    "grating_coupler_dual_pol": "grating_coupler_dual_pol",
    "grating_coupler_elliptical": "grating_coupler_elliptical",
    "grating_coupler_elliptical_arbitrary": "grating_coupler_elliptical_arbitrary",
    "grating_coupler_elliptical_lumerical": "grating_coupler_elliptical_lumerical",
    "grating_coupler_elliptical_lumerical_etch70": "grating_coupler_elliptical_lumerical",
    "grating_coupler_elliptical_te": "grating_coupler_elliptical",
    "grating_coupler_elliptical_tm": "grating_coupler_elliptical",
    "grating_coupler_elliptical_trenches": "grating_coupler_elliptical_trenches",
    "grating_coupler_elliptical_uniform": "grating_coupler_elliptical_arbitrary",
    "grating_coupler_loss": "grating_coupler_loss",
    "grating_coupler_rectangular": "grating_coupler_rectangular",
    "grating_coupler_rectangular_arbitrary": "grating_coupler_rectangular_arbitrary",
    "grating_coupler_te": "grating_coupler_elliptical_trenches",
    "grating_coupler_tm": "grating_coupler_elliptical_trenches",
    "grating_coupler_tree": "grating_coupler_tree",
}
# fmt: on

if not TYPE_CHECKING:

    @_lazy_package
    def __getattr__(name: str) -> object:
        return _lazy_getattr(__name__, globals(), _EXPORTS, _MODULES, name)


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_EXPORTS) | set(_MODULES))


__all__ = [*_EXPORTS]
