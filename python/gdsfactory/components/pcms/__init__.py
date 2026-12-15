"""Pcms component factories."""

from gdsfactory.component_functions.pcms.cutback_loss import cutback_loss_spirals

from .alignment_mark_cross import alignment_mark_cross
from .cavity import cavity
from .cdsem_all import cdsem_all
from .cdsem_bend180 import cdsem_bend180
from .cdsem_coupler import cdsem_coupler
from .cdsem_straight import cdsem_straight
from .cdsem_straight_density import cdsem_straight_density
from .cutback_2x2 import bendu_double, cutback_2x2, straight_double
from .cutback_bend import (
    cutback_bend,
    cutback_bend90,
    cutback_bend90circular,
    cutback_bend180,
    cutback_bend180circular,
    staircase,
)
from .cutback_component import cutback_component, cutback_component_mirror
from .cutback_splitter import cutback_splitter
from .greek_cross import _electrical_cross, greek_cross, greek_cross_with_pads
from .litho_calipers import litho_calipers
from .litho_ruler import litho_ruler
from .litho_steps import litho_steps
from .resistance_meander import (
    resistance_meander,
    resistance_meander_net,
    resistance_meander_row,
)
from .resistance_sheet import resistance_sheet
from .resolution_test_pattern import resolution_test_pattern
from .ruler import ruler
from .vernier_scale import vernier_scale
from .verniers import verniers
from .version_stamp import pixel, qrcode, version_stamp

__all__ = [
    "_electrical_cross",
    "alignment_mark_cross",
    "bendu_double",
    "cavity",
    "cdsem_all",
    "cdsem_bend180",
    "cdsem_coupler",
    "cdsem_straight",
    "cdsem_straight_density",
    "cutback_2x2",
    "cutback_bend",
    "cutback_bend180",
    "cutback_bend180circular",
    "cutback_bend90",
    "cutback_bend90circular",
    "cutback_component",
    "cutback_component_mirror",
    "cutback_loss_spirals",
    "cutback_splitter",
    "greek_cross",
    "greek_cross_with_pads",
    "litho_calipers",
    "litho_ruler",
    "litho_steps",
    "pixel",
    "qrcode",
    "resistance_meander",
    "resistance_meander_net",
    "resistance_meander_row",
    "resistance_sheet",
    "resolution_test_pattern",
    "ruler",
    "staircase",
    "straight_double",
    "vernier_scale",
    "verniers",
    "version_stamp",
]
