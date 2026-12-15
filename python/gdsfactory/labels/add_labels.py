"""gdsfactory10's mirror of gdsfactory9's ``labels/add_labels.py``."""

from __future__ import annotations

from typing import TYPE_CHECKING

from gdsfactory import _gdsf

if TYPE_CHECKING:
    from typing import Sequence

    import gdsfactory.typings as gt
    from gdsfactory._gdsf import Component
    from gdsfactory.typings import LayerSpec, Ports


from gdsfactory._migration import mirrors

__all__ = ["add_port_labels"]


def _add_label(
    component: _gdsf.Component,
    text: str,
    position: tuple[float, float],
    layer: gt.LayerSpec,
) -> None:
    """A text label via the Rust `Component.add_label`."""
    component.add_label(tuple(layer), float(position[0]), float(position[1]), str(text))


@mirrors("gdsfactory.labels.add_labels.add_port_labels")
def add_port_labels(
    component: Component,
    ports: Ports,
    layer: LayerSpec,
    texts: Sequence[str] | None = None,
) -> Component:
    """Add a text label at each port's center, as gdsfactory9's.

    Args:
        component: to add the labels.
        ports: list of ports to add the labels.
        layer: layer to add the labels.
        texts: text to add to the labels. Defaults to port names.

    Returns:
        Resulting component.

    Example:
        ```gdsf
        import gdsfactory as gf
        from gdsfactory.labels.add_labels import add_port_labels

        c = gf.Component()
        ref = c << gf.components.straight(length=10)
        add_port_labels(c, ref.ports, layer=(66, 0))
        len(c.labels())
        ```
    """
    texts = texts or [port.name for port in ports if port.name is not None]
    for text, port in zip(texts, ports):
        _add_label(component, text, port.center, layer)
    return component
