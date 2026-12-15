"""gdsfactory10's mirror of gdsfactory9's ``routing/resolve_pins.py``.

Resolves a pin pair to the closest port pair. A pin is gdsfactory10's own; the functions duck-type (anything with a `.ports`
sequence works), so a bare `Port` is accepted too.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from gdsfactory._gdsf import Port
from gdsfactory._migration import mirrors

if TYPE_CHECKING:
    import gdsfactory as gf
    from gdsfactory.typings import Pin


__all__ = ["resolve_pin_pair", "resolve_pins"]


def _ports_of(pin: gf.Port | Pin) -> list[gf.Port]:
    """A pin's ports, or the single port when a bare `Port` was given."""
    ports = getattr(pin, "ports", None)
    if ports is not None:
        return list(ports)
    if not isinstance(pin, Port):
        raise TypeError("expected a port or a pin with ports")
    return [pin]


@mirrors("gdsfactory.routing.resolve_pins.resolve_pin_pair")
def resolve_pin_pair(pin_a: Pin, pin_b: Pin) -> tuple[Port, Port]:
    """The closest `(port_from_a, port_from_b)` pair, as gdsfactory9's.

    `pin_a`/`pin_b` are duck-typed (anything with `.ports`), so a bare `Port`
    works as its own single-port pin.

    Args:
        pin_a: first Pin.
        pin_b: second Pin.

    Returns:
        Tuple of (port_from_a, port_from_b) with minimum distance.

    Example:
        ```gdsf
        import gdsfactory as gf
        from gdsfactory.routing.resolve_pins import resolve_pin_pair

        s = gf.components.straight(length=10)
        pa, pb = resolve_pin_pair(s.ports["o1"], s.ports["o2"])
        (pa.name, pb.name)
        ```
    """
    ports_a = _ports_of(pin_a)
    ports_b = _ports_of(pin_b)
    if not ports_a:
        raise ValueError(f"Pin {getattr(pin_a, 'name', None)!r} has no ports.")
    if not ports_b:
        raise ValueError(f"Pin {getattr(pin_b, 'name', None)!r} has no ports.")

    best_dist = math.inf
    best_pair = None
    for pa in ports_a:
        ax, ay = pa.center
        for pb in ports_b:
            bx, by = pb.center
            dist = math.hypot(ax - bx, ay - by)
            if dist < best_dist:
                best_dist = dist
                best_pair = (pa, pb)
    return best_pair


@mirrors("gdsfactory.routing.resolve_pins.resolve_pins")
def resolve_pins(pins1: list[Pin], pins2: list[Pin]) -> tuple[list[Port], list[Port]]:
    """Resolve pin lists to port lists, as gdsfactory9's.

    Args:
        pins1: list of source Pins.
        pins2: list of destination Pins. Must be same length as pins1.

    Returns:
        Tuple of (resolved_ports1, resolved_ports2).

    Example:
        ```gdsf
        import gdsfactory as gf
        from gdsfactory.routing.resolve_pins import resolve_pins

        s = gf.components.straight(length=10)
        p1, p2 = resolve_pins([s.ports["o1"]], [s.ports["o2"]])
        ([p.name for p in p1], [p.name for p in p2])
        ```
    """
    if len(pins1) != len(pins2):
        raise ValueError("lists must be the same length")
    ports1 = []
    ports2 = []
    for pin1, pin2 in zip(pins1, pins2):
        port1, port2 = resolve_pin_pair(pin1, pin2)
        ports1.append(port1)
        ports2.append(port2)
    return ports1, ports2
