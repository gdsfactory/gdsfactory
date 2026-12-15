"""gdsfactory9's `component_sequence` and its helpers, mirrored."""

import gdsfactory as gf

from gdsfactory.component_functions.containers.component_sequence import (
    SequenceGenerator,
    _flip_ref,
    component_sequence as _component_sequence,
    parse_component_name,
)

__all__ = [
    "SequenceGenerator",
    "component_sequence",
    "parse_component_name",
    "_flip_ref",
]


@gf.cell
def component_sequence(
    sequence,
    symbol_to_component,
    ports_map=None,
    port_name1="o1",
    port_name2="o2",
    start_orientation=0.0,
):
    """A cascade of the components a sequence string spells, connected in order."""
    return _component_sequence(
        sequence=sequence,
        symbol_to_component=symbol_to_component,
        ports_map=ports_map,
        port_name1=port_name1,
        port_name2=port_name2,
        start_orientation=start_orientation,
    )
