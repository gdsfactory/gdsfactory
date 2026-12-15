"""containers.component_sequence: gdsfactory9's sequence container, rebuilt with gdsfactory10."""

from collections import Counter
from collections.abc import Mapping

import gdsfactory as gf
import gdsfactory.typings as gt

__all__ = ["SequenceGenerator", "component_sequence", "parse_component_name"]


class SequenceGenerator:
    """gdsfactory9's sequence generator: a start, a repeated middle and an end."""

    def __init__(
        self,
        start_sequence: str = "IL",
        repeated_sequence: str = "ASASBSBS",
        end_sequence: str = "LO",
    ) -> None:
        self.start_sequence = start_sequence
        self.end_sequence = end_sequence
        self.repeated_sequence = repeated_sequence

    def get_sequence(self, n: int = 2) -> str:
        """The sequence with the repeated part `n` times."""
        return self.start_sequence + n * self.repeated_sequence + self.end_sequence


def parse_component_name(name: str) -> tuple[str, bool]:
    """A symbol, and whether it is prefixed with `!` (mirror it).

    `"!A"` is `("A", True)`; `"A"` is `("A", False)`; a lone `"!"` is itself,
    because it is a symbol that a sequence may name.
    """
    return (name[1:], True) if len(name) != 1 and name[0] == "!" else (name, False)


def _flip_ref(reference: gf.Instance, port_name: str) -> gf.Instance:
    """Reflect `reference` about the axis through `port_name`.

    gdsfactory9's `_flip_ref`: a west/east port mirrors about the y of its own
    center, a north/south one about the x. gdsfactory10's `mirror_x`/`mirror_y` are the
    same reflection, named as the axis they mirror about.
    """
    if port_name not in reference.ports:
        names = [port.name for port in reference.ports]
        raise ValueError(
            f"port_name={port_name!r} not in {reference.parent_cell.name!r} {names}"
        )
    port = reference.ports[port_name]
    if port.orientation in (0, 180):
        reference.mirror_y(port.center[1])
    else:
        reference.mirror_x(port.center[0])
    return reference


def component_sequence(
    sequence: str,
    symbol_to_component: Mapping[str, tuple[gt.ComponentSpecOrComponent, str, str]],
    ports_map: dict[str, tuple[str, str]] | None = None,
    port_name1: str = "o1",
    port_name2: str = "o2",
    start_orientation: float = 0.0,
) -> gf.Component:
    """Returns component from ASCII sequence.

    if you prefix a symbol with ! it mirrors the component

    Args:
        sequence: a string or a list of symbols.
        symbol_to_component: maps symbols to (component, input, output).
        ports_map: (optional) extra port mapping using the convention. {port_name: (alias_name, port_name)}
        port_name1: input port_name.
        port_name2: output port_name.
        start_orientation: in degrees.

    Returns:
        component: containing the sequence of sub-components
            instantiated and connected together in the sequence order.

    Example:
        ```python
        import gdsfactory as gf

        bend180 = gf.components.bend_circular180()
        wg_pin = gf.components.straight_pin(length=40)
        wg = gf.components.straight()

        # Define a map between symbols and (component, input port, output port)
        symbol_to_component = {
        "A": (bend180, 'o1', 'o2'),
        "B": (bend180, 'o2', 'o1'),
        "H": (wg_pin, 'o1', 'o2'),
        "-": (wg, 'o1', 'o2'),
        }

        # Each character in the sequence represents a component
        s = "AB-H-H-H-H-BA"
        c = gf.components.component_sequence(sequence=s, symbol_to_component=symbol_to_component)
        c.plot()
    ```

    Notes:
        A cascade of the components a sequence string spells, connected in order.
        Each symbol names `(component, input port, output port)`, and a symbol
        prefixed with `!` is mirrored before it is connected. The first symbol's
        input port becomes `port_name1` and the last one's output port `port_name2`;
        `ports_map` adds a port for a named instance's port.
    """
    ports_map = ports_map or {}
    counter: Counter[str] = Counter()
    component = gf.Component("component_sequence")

    symbol = sequence[0] if "!" not in sequence[0] else sequence[:2]
    index = 2 if "!" in sequence[0] else 1
    name_start_device, do_flip = parse_component_name(symbol)
    component_input, input_port, prev_port = symbol_to_component[name_start_device]
    prev_device = component.add_ref(
        gf.get_component(component_input), name=f"{symbol}{index}"
    )
    counter.update({name_start_device: 1})

    if do_flip:
        prev_device = _flip_ref(prev_device, input_port)
    prev_device.rotate(start_orientation)

    try:
        component.add_port(name=port_name1, port=prev_device.ports[input_port])
    except KeyError as error:
        names = [port.name for port in prev_device.ports]
        raise KeyError(
            f"{prev_device.parent_cell.name!r} input_port {input_port!r} not in {names}"
        ) from error

    reference, next_port = None, None
    while index < len(sequence):
        symbol = sequence[index]
        if symbol == "!":
            # A trailing `!` has nothing to mirror, so it is skipped.
            if index + 1 >= len(sequence):
                index += 1
                continue
            symbol = sequence[index + 1]
            do_flip = True
            index += 1
        else:
            do_flip = False
        index += 1

        component_i, input_port, next_port = symbol_to_component[symbol]
        component_i = gf.get_component(component_i)
        counter.update({symbol: 1})
        reference = component.add_ref(component_i, name=f"{symbol}{counter[symbol]}")

        if do_flip:
            reference = _flip_ref(reference, input_port)

        try:
            reference.connect(input_port, prev_device.ports[prev_port])
        except KeyError as error:
            names = [port.name for port in prev_device.ports]
            raise KeyError(
                f"{prev_device.parent_cell.name!r} port {prev_port!r} not in {names}"
            ) from error

        prev_device = reference
        prev_port = next_port

    # A one-symbol sequence never enters the loop, so its only instance is both
    # the first and the last.
    if len(sequence) == 1:
        reference = prev_device
        next_port = prev_port

    component.add_port(name=port_name2, port=reference.ports[next_port])

    for name, (reference_name, alias_port_name) in ports_map.items():
        component.add_port(
            name=name, port=component.insts[reference_name].ports[alias_port_name]
        )

    return component
