"""Mzis component factories."""

from __future__ import annotations

from typing import TYPE_CHECKING

from gdsfactory._lazy import _lazy_getattr, _lazy_package

if TYPE_CHECKING:
    from .mzi import mzi as mzi
    from .mzi import mzi1x2 as mzi1x2
    from .mzi import mzi1x2_2x2 as mzi1x2_2x2
    from .mzi import mzi1x2_2x2_heater as mzi1x2_2x2_heater
    from .mzi import mzi2x2_2x2 as mzi2x2_2x2
    from .mzi import mzi2x2_2x2_phase_shifter as mzi2x2_2x2_phase_shifter
    from .mzi import mzi_coupler as mzi_coupler
    from .mzi import mzi_phase_shifter as mzi_phase_shifter
    from .mzi import (
        mzi_phase_shifter_top_heater_metal as mzi_phase_shifter_top_heater_metal,
    )
    from .mzi import mzi_pin as mzi_pin
    from .mzi import mzm as mzm
    from .mzi_lattice import mzi_lattice as mzi_lattice
    from .mzi_lattice import mzi_lattice_mmi as mzi_lattice_mmi
    from .mzi_pads_center import mzi_pads_center as mzi_pads_center
    from .mzit import mzit as mzit
    from .mzit import mzit_lattice as mzit_lattice

    def __getattr__(name: str) -> object: ...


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
