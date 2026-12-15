import math
import gdsfactory as gf
from gdsfactory.component_functions import _geometry as geometry
from gdsfactory.component_functions.tapers._helpers import core
from gdsfactory.component_functions.xsections import metal_routing
import gdsfactory.component_functions as cf


@gf.cell
def wire_corner(
    cross_section: gf.cross_section.CrossSectionSpec = None,
    width=None,
    port_names=("e1", "e2"),
    port_types=("electrical", "electrical"),
    radius=None,
):
    """Returns 45 degrees electrical corner wire.

    Args:
        cross_section: spec.
        width: optional width. Defaults to cross_section width.
        port_names: port names.
        port_types: port types.
        radius: ignored.

    Notes:
        A square metal corner: in from the west (`e1`), out to the north (`e2`).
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
    radius=10.0,
    cross_section: gf.cross_section.CrossSectionSpec = None,
    layer=None,
    width=None,
    with_corner90_ports=True,
):
    """Returns 90 degrees electrical corner wire.

    Args:
        radius: in um.
        cross_section: spec.
        layer: optional layer.
        width: optional width.
        with_corner90_ports: if True adds ports at 90 degrees.

    Notes:
        A 45-degree chamfered metal corner of `radius`: in from the west at the
        origin (`e1`), out to the north at `(radius, radius)` (`e2`).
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
    cross_section: gf.cross_section.CrossSectionSpec = "metal_routing", port_type=None
):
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
    radius=0.0, cross_section: gf.cross_section.CrossSectionSpec = None, width=None
):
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
