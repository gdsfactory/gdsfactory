"""gdsfactory9's `component_sequence` and its helpers, mirrored."""

from collections.abc import Mapping

import gdsfactory as gf
import gdsfactory.typings as gt
from gdsfactory.component_functions.containers.component_sequence import (
    SequenceGenerator,
    _flip_ref,
    parse_component_name,
)
from gdsfactory.component_functions.containers.component_sequence import (
    component_sequence as _component_sequence,
)

__all__ = [
    "SequenceGenerator",
    "component_sequence",
    "parse_component_name",
    "_flip_ref",
]


@gf.cell
def component_sequence(
    sequence: str,
    symbol_to_component: Mapping[str, tuple[gt.ComponentSpecOrComponent, str, str]],
    ports_map: dict[str, tuple[str, str]] | None = None,
    port_name1: str = "o1",
    port_name2: str = "o2",
    start_orientation: float = 0.0,
) -> gf.Component:
    """A cascade of the components a sequence string spells, connected in order."""
    return _component_sequence(
        sequence=sequence,
        symbol_to_component=symbol_to_component,
        ports_map=ports_map,
        port_name1=port_name1,
        port_name2=port_name2,
        start_orientation=start_orientation,
    )
