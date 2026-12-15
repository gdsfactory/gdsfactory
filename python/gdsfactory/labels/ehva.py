"""gdsfactory10's mirror of gdsfactory9's ``labels/ehva.py``."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from gdsfactory._gdsf import Component
    from gdsfactory.typings import Layer


from gdsfactory._migration import mirrors

__all__ = ["add_label_ehva", "ignore", "prefix_to_type_default"]

ignore = (
    "cross_section",
    "decorator",
    "cross_section1",
    "cross_section2",
    "contact",
    "pad",
)
"""Settings keys the EHVA label ignores."""

prefix_to_type_default = {
    "opt": "OPTICALPORT",
    "pad": "ELECTRICALPORT",
    "vertical_dc": "ELECTRICALPORT",
    "optical": "OPTICALPORT",
    "loopback": "OPTICALPORT",
}
"""Port prefix to EHVA port type."""


@mirrors("gdsfactory.labels.ehva.add_label_ehva")
def add_label_ehva(
    component: Component,
    die: str = "demo",
    prefix_to_type: dict[str, str] = prefix_to_type_default,
    layer: Layer = (66, 0),
    metadata_ignore: list[str] | None = None,
    metadata_include_parent: list[str] | None = None,
    metadata_include_child: list[str] | None = None,
) -> Component:
    """Add an EHVA measurement label, as gdsfactory9's.

    Re-modeled: `layer` is a `(layer, datatype)` pair and ports are selected by
    prefix (gdsfactory10 ports carry a cross-section, not a `port_type`).

    Args:
        component: to add labels to.
        die: string.
        prefix_to_type: dict of port prefix to port type.
        layer: text label layer.
        metadata_ignore: list of settings keys to ignore. Works with flatdict setting:subsetting.
        metadata_include_parent: includes parent metadata. Works with flatdict setting:subsetting.
        metadata_include_child: includes child metadata.

    Returns:
        Resulting component.

    Example:
        ```gdsf
        import gdsfactory as gf
        from gdsfactory.labels.ehva import add_label_ehva

        c = gf.Component()
        ref = c << gf.components.straight(length=10)
        c.add_ports(ref.ports)
        add_label_ehva(c, die="demo", layer=(66, 0))
        len(c.labels())
        ```
    """
    from gdsfactory.port import select_ports_list
    from gdsfactory.snap import snap_to_grid as snap

    metadata_ignore = metadata_ignore or []
    metadata_include_parent = metadata_include_parent or []
    metadata_include_child = metadata_include_child or []

    text = f"""DIE NAME:{die}
CIRCUIT NAME:{component.name}
"""
    info = []
    settings = dict(component.settings.items()) if component.settings else {}
    info += [
        f"CIRCUITINFO NAME: {key}, VALUE: {value}"
        for key, value in settings.items()
        if key not in metadata_ignore and isinstance(value, (int, float, str))
    ]
    info += [
        f"CIRCUITINFO NAME: {key}, VALUE: {settings.get(key)}"
        for key in metadata_include_parent
        if settings.get(key)
    ]
    info += [
        f"CIRCUITINFO NAME: {key}, VALUE: {settings.get(key)}"
        for key in metadata_include_child
        if settings.get(key)
    ]
    text += "\n".join(info)
    text += "\n"

    info = []
    ports = list(component.ports)
    for prefix, port_type_ehva in prefix_to_type.items():
        info += [
            f"{port_type_ehva} NAME: {port.name} TYPE: {port_type_ehva}, "
            f"POSITION RELATIVE:({snap(port.center[0])}, {snap(port.center[1])}),"
            f" ORIENTATION: {port.orientation}"
            for port in select_ports_list(ports, prefix=prefix)
        ]
    text += "\n".join(info)

    component.add_label(tuple(layer), 0.0, 0.0, text)
    return component
