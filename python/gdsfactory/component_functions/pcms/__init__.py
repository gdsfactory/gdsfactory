"""Pcms component factories."""

from __future__ import annotations

from typing import TYPE_CHECKING

from gdsfactory._lazy import _lazy_getattr, _lazy_package

if TYPE_CHECKING:
    from .alignment_mark_cross import alignment_mark_cross as alignment_mark_cross
    from .cavity import cavity as cavity
    from .cdsem_all import cdsem_all as cdsem_all
    from .cdsem_bend180 import cdsem_bend180 as cdsem_bend180
    from .cdsem_coupler import cdsem_coupler as cdsem_coupler
    from .cdsem_straight import cdsem_straight as cdsem_straight
    from .cdsem_straight_density import cdsem_straight_density as cdsem_straight_density
    from .cutback_2x2 import bendu_double as bendu_double
    from .cutback_2x2 import cutback_2x2 as cutback_2x2
    from .cutback_2x2 import straight_double as straight_double
    from .cutback_bend import cutback_bend as cutback_bend
    from .cutback_bend import cutback_bend90 as cutback_bend90
    from .cutback_bend import cutback_bend90circular as cutback_bend90circular
    from .cutback_bend import cutback_bend180 as cutback_bend180
    from .cutback_bend import cutback_bend180circular as cutback_bend180circular
    from .cutback_bend import staircase as staircase
    from .cutback_component import cutback_component as cutback_component
    from .cutback_component import cutback_component_mirror as cutback_component_mirror
    from .cutback_loss import cutback_loss_spirals as cutback_loss_spirals
    from .cutback_splitter import cutback_splitter as cutback_splitter
    from .greek_cross import _electrical_cross as _electrical_cross
    from .greek_cross import greek_cross as greek_cross
    from .greek_cross import greek_cross_with_pads as greek_cross_with_pads
    from .litho_calipers import litho_calipers as litho_calipers
    from .litho_ruler import litho_ruler as litho_ruler
    from .litho_steps import litho_steps as litho_steps
    from .resistance_meander import resistance_meander as resistance_meander
    from .resistance_meander import resistance_meander_net as resistance_meander_net
    from .resistance_meander import resistance_meander_row as resistance_meander_row
    from .resistance_sheet import resistance_sheet as resistance_sheet
    from .resolution_test_pattern import (
        resolution_test_pattern as resolution_test_pattern,
    )
    from .ruler import ruler as ruler
    from .vernier_scale import vernier_scale as vernier_scale
    from .verniers import verniers as verniers
    from .version_stamp import pixel as pixel
    from .version_stamp import qrcode as qrcode
    from .version_stamp import version_stamp as version_stamp

    def __getattr__(name: str) -> object: ...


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
    "cutback_loss_spirals": "cutback_loss",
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
