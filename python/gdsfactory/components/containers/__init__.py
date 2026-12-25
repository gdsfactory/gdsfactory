"""Containers component factories."""

from . import array_component as array_component
from . import extension as extension
from .add_fiber_array_optical_south_electrical_north import (
    add_fiber_array_optical_south_electrical_north,
)
from .add_termination import add_termination
from .add_trenches import add_trenches, add_trenches90
from .array_component import array
from .array_hexagonal import array_hexagonal
from .array_polar import array_polar
from .blackbox import blackbox
from .component_sequence import (
    SequenceGenerator,
    component_sequence,
    parse_component_name,
)
from .copy_layers import copy_layers
from .extend_ports_list import extend_ports_list
from .extension import extend_ports, line, move_polar_rad_copy
from .pack_doe import pack_doe_grid
from .splitter_chain import splitter_chain
from .splitter_tree import splitter_tree, switch_tree

__all__ = [
    "add_fiber_array_optical_south_electrical_north",
    "add_termination",
    "add_trenches",
    "add_trenches90",
    "array",
    "array_hexagonal",
    "component_sequence",
    "SequenceGenerator",
    "parse_component_name",
    "array_polar",
    "blackbox",
    "copy_layers",
    "extend_ports",
    "extend_ports_list",
    "line",
    "move_polar_rad_copy",
    "pack_doe_grid",
    "splitter_chain",
    "splitter_tree",
    "switch_tree",
]
