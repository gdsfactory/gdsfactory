"""vias.via_corner: gdsfactory-compatible cells rebuilt with gdsfactory10."""

from typing import Any

import gdsfactory as gf
import gdsfactory.typings as gt
from gdsfactory.component_functions.vias._helpers import _fill
from gdsfactory.cross_section import metal2, metal3
from gdsfactory.port import select_ports

__all__ = ["via_corner"]


def via_corner(
    cross_section: tuple[
        tuple[gf.cross_section.CrossSectionSpec, tuple[int, ...]], ...
    ] = (
        (metal2, (0, 180)),
        (metal3, (90, 270)),
    ),
    vias: tuple[gt.ComponentSpecOrComponent] = ("via1",),
    layers_labels: tuple[str, ...] = ("m2", "m3"),
    *,
    compass: gt.ComponentSpecOrComponent,
    **kwargs: Any,
) -> gf.Component:
    """Returns Corner via.

    Use in place of wire_corner to route between two layers.

    Args:
        cross_section: list of cross_section, orientation pairs.
        vias: vias to use to fill the rectangles.
        layers_labels: Labels to use for each layer.

    Notes:
        A corner via between two metal cross-sections: each profile's plate laid
        out as a `compass`, the smaller plate filled by the `vias`. As gdsfactory9's;
        `cross_section` pairs each profile with the orientations its port may take,
        and `kwargs` are cross-section settings.
    """
    cross_sections = [gf.get_cross_section(x[0], **kwargs) for x in cross_section]
    port_orientations = [x[1] for x in cross_section]
    widths = heights = [x.width for x in cross_sections]
    layers = [x.layer for x in cross_sections]
    layers_ports = layers

    max_width = max(widths)
    max_height = max(heights)
    min_height = min(heights)
    min_width = min(widths)

    c = gf.Component("via_corner")
    c.info["size"] = (float(max_width), float(max_height))
    c.info["length"] = max(max_width, max_height)

    port_type = "electrical"
    for i, layer in enumerate(layers):
        ref = c << gf.get_cell(compass)(
            size=(widths[i], heights[i]), layer=layer, port_type=port_type
        )
        if layer in layers_ports:
            orientations = port_orientations[i]
            if (90 in orientations) or (270 in orientations):
                orientation = 90
            elif (0 in orientations) or (180 in orientations):
                orientation = 180
            else:
                raise ValueError(f"Port orientation {orientations} not valid.")
            ports = select_ports(ref.ports, orientation=orientation)
            c.add_ports(ports, prefix=f"{layers_labels[i]}_")

    for via in vias:
        _fill(c, min_width, min_height, gf.get_cell(via)())

    electrical = [port.name for port in c.ports if port.port_type == "electrical"]
    if electrical:
        c.add_pin("pad", electrical)
    return c
