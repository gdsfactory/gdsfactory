"""Mzis component factories."""

from __future__ import annotations

from typing import TYPE_CHECKING

from gdsfactory._lazy import _lazy_getattr, _lazy_package

if TYPE_CHECKING:
    from gdsfactory._cell import _Cell

    def __getattr__(name: str) -> _Cell[...]: ...


_MODULES = ()

# fmt: off
_EXPORTS = {
    "mzi": "mzi",
    "mzi1x2": "mzi",
    "mzi1x2_2x2": "mzi",
    "mzi1x2_2x2_heater": "mzi",
    "mzi2x2_2x2": "mzi",
    "mzi2x2_2x2_phase_shifter": "mzi",
    "mzi_coupler": "mzi",
    "mzi_lattice": "mzi_lattice",
    "mzi_lattice_mmi": "mzi_lattice",
    "mzi_pads_center": "mzi_pads_center",
    "mzi_phase_shifter": "mzi",
    "mzi_phase_shifter_top_heater_metal": "mzi",
    "mzi_pin": "mzi",
    "mzit": "mzit",
    "mzit_lattice": "mzit",
    "mzm": "mzi",
}
# fmt: on

if not TYPE_CHECKING:

    @_lazy_package
    def __getattr__(name: str) -> object:
        return _lazy_getattr(__name__, globals(), _EXPORTS, _MODULES, name)


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_EXPORTS) | set(_MODULES))


__all__ = [*_EXPORTS]
