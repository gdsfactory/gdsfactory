from collections.abc import Sequence

import gdsfactory as gf
import gdsfactory.component_functions as cf
import gdsfactory.typings as gt

__all__ = [
    "wire_corner",
    "wire_corner45",
    "wire_corner45_straight",
    "wire_corner_sections",
]


@gf.cell
def wire_corner(
    cross_section: gf.cross_section.CrossSectionSpec | None = None,
    width: float | None = None,
    port_names: Sequence[str] = ("e1", "e2"),
    port_types: Sequence[str] = ("electrical", "electrical"),
    radius: float | None = None,
) -> gf.Component:
    """Return a square 90-degree electrical corner.

    Args:
        cross_section: spec.
        width: optional width. Defaults to cross_section width.
        port_names: port names.
        port_types: port types.
        radius: ignored.

    Notes:
        A square metal corner: in from the west (`e1`), out to the north (`e2`).
        For a multiband profile the square and both ports use only the first
        designated core. Use `wire_corner_sections` to turn all bands of a
        symmetric profile. Its footprint and port positions can differ.
        `radius` is accepted and ignored, as gdsfactory9's.
    """
    return cf.wire_corner(
        cross_section=cross_section,
        width=width,
        port_names=port_names,
        port_types=port_types,
        radius=radius,
    )


@gf.cell
def wire_corner45(
    radius: float = 10.0,
    cross_section: gf.cross_section.CrossSectionSpec | None = None,
    layer: gt.LayerSpec | None = None,
    width: float | None = None,
    with_corner90_ports: bool = True,
) -> gf.Component:
    """Returns 90 degrees electrical corner wire.

    Args:
        radius: in um.
        cross_section: spec.
        layer: optional layer.
        width: optional width.
        with_corner90_ports: if True adds ports at 90 degrees.

    Notes:
        A 45-degree chamfered metal corner of `radius` with squared ends: in
        from the west at `(-d, 0)` (`e1`), out to the north at `(radius,
        radius + d)` (`e2`), where `d` is `sqrt(2) * width` rounded to the 1 nm
        grid. `with_corner90_ports=False` keeps the mitre, whose 45-degree tips
        are the ports.
    """
    return cf.wire_corner45(
        radius=radius,
        cross_section=cross_section,
        layer=layer,
        width=width,
        with_corner90_ports=with_corner90_ports,
    )


@gf.cell
def wire_corner_sections(
    cross_section: gf.cross_section.CrossSectionSpec = "metal_routing",
    port_type: str | None = None,
) -> gf.Component:
    """Returns 90 degrees electrical corner wire, where all cross_section sections properly represented.

    Works well with symmetric cross_sections, not quite ready for asymmetric.

    Args:
        cross_section: spec.
        port_type: "electrical" or "optical".

    Notes:
        A square corner of every band of `cross_section`, each band turning
        at its own offset: in from the west (`e1`), out to the north (`e2`).
    """
    return cf.wire_corner_sections(cross_section=cross_section, port_type=port_type)


@gf.cell(symbol="wire_corner")
def wire_corner45_straight(
    radius: float | None = 0.0,
    cross_section: gf.cross_section.CrossSectionSpec | None = None,
    width: float | None = None,
) -> gf.Component:
    """Returns 45 degrees wire straight ends.

    Args:
        radius: of the corner. Defaults to width.
        cross_section: metal_routing.
        width: of the wire.

    Notes:
        A wire that runs east half a radius, turns 45 degrees, then runs north:
        in from the west at the origin (`e1`), out to the north at `(radius,
        radius)` (`e2`). `radius` 0 uses the cross-section's (gdsfactory9's
        `wire_corner45_straight`).
    """
    return cf.wire_corner45_straight(
        radius=radius, cross_section=cross_section, width=width
    )
