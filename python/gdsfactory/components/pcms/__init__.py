"""Pcms component factories."""

from __future__ import annotations

from typing import TYPE_CHECKING

from gdsfactory._lazy import _lazy_getattr, _lazy_package

if TYPE_CHECKING:
    from gdsfactory._cell import _Cell
    from gdsfactory.component_functions.pcms.cutback_loss import (
        cutback_loss_spirals as cutback_loss_spirals,
    )

    def __getattr__(name: str) -> _Cell[...]: ...


_MODULES = ()

# fmt: off
_EXPORTS = {
    "_electrical_cross": "greek_cross",
    "alignment_mark_cross": "alignment_mark_cross",
    "bendu_double": "cutback_2x2",
    "cavity": "cavity",
    "cdsem_all": "cdsem_all",
    "cdsem_bend180": "cdsem_bend180",
    "cdsem_coupler": "cdsem_coupler",
    "cdsem_straight": "cdsem_straight",
    "cdsem_straight_density": "cdsem_straight_density",
    "cutback_2x2": "cutback_2x2",
    "cutback_bend": "cutback_bend",
    "cutback_bend180": "cutback_bend",
    "cutback_bend180circular": "cutback_bend",
    "cutback_bend90": "cutback_bend",
    "cutback_bend90circular": "cutback_bend",
    "cutback_component": "cutback_component",
    "cutback_component_mirror": "cutback_component",
    "cutback_loss_spirals": "gdsfactory.component_functions.pcms.cutback_loss",
    "cutback_splitter": "cutback_splitter",
    "greek_cross": "greek_cross",
    "greek_cross_with_pads": "greek_cross",
    "litho_calipers": "litho_calipers",
    "litho_ruler": "litho_ruler",
    "litho_steps": "litho_steps",
    "pixel": "version_stamp",
    "qrcode": "version_stamp",
    "resistance_meander": "resistance_meander",
    "resistance_meander_net": "resistance_meander",
    "resistance_meander_row": "resistance_meander",
    "resistance_sheet": "resistance_sheet",
    "resolution_test_pattern": "resolution_test_pattern",
    "ruler": "ruler",
    "staircase": "cutback_bend",
    "straight_double": "cutback_2x2",
    "vernier_scale": "vernier_scale",
    "verniers": "verniers",
    "version_stamp": "version_stamp",
}
# fmt: on

if not TYPE_CHECKING:

    @_lazy_package
    def __getattr__(name: str) -> object:
        return _lazy_getattr(__name__, globals(), _EXPORTS, _MODULES, name)


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_EXPORTS) | set(_MODULES))


__all__ = [*_EXPORTS]
