"""waveguides.straight_heater_meander: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import math
from collections.abc import Sequence

import gdsfactory as gf
import gdsfactory.routing as routing
import gdsfactory.typings as gt
from gdsfactory.component_functions.xsections import heater_metal

__all__ = ["straight_heater_meander"]


def straight_heater_meander(
    length: float = 300.0,
    spacing: float = 2.0,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
    heater_width: float = 2.5,
    extension_length: float = 15.0,
    layer_heater: gt.LayerSpec = "HEATER",
    radius: float | None = 0.0,
    via_stack: gt.ComponentSpecOrComponent | None = "via_stack_heater_mtop",
    port_orientation1: float | None = -1.0,
    port_orientation2: float | None = -1.0,
    heater_taper_length: float = 10.0,
    straight_widths: Sequence[float] = (),
    taper_length: float = 10.0,
    n: int | None = 3,
    *,
    straight: gt.ComponentSpecOrComponent,
    taper: gt.ComponentSpecOrComponent,
    taper_cross_section_linear: gt.ComponentSpecOrComponent,
    extend_ports: gt.ComponentSpecOrComponent,
) -> gf.Component:
    """Returns a meander based heater.

    based on SungWon Chung, Makoto Nakai, and Hossein Hashemi,
    Low-power thermo-optic silicon modulator for large-scale photonic integrated systems
    Opt. Express 27, 13430-13459 (2019)
    <https://www.osapublishing.org/oe/abstract.cfm?URI=oe-27-9-13430>

    Args:
        length: total length of the optical path.
        spacing: waveguide spacing (center to center).
        cross_section: for waveguide.
        heater_width: for heater.
        extension_length: of input and output optical ports.
        layer_heater: for top heater, if None, it does not add a heater.
        radius: for the meander bends. Defaults to cross_section radius.
        via_stack: heater contacts, or None to omit them.
        port_orientation1: in degrees. None adds all orientations.
        port_orientation2: in degrees. None adds all orientations.
        heater_taper_length: minimizes current concentrations from heater to via_stack.
        straight_widths: widths of the straight sections.
        taper_length: from the cross_section.
        n: number of straight sections.

    Notes:
        A meander heater: `n` parallel straights looped back with `route_single`,
        a heater straight above them and a via stack at each of its ends.
    """
    cross_section = gf.get_cross_section(cross_section)
    if n and straight_widths:
        raise ValueError("n and straight_widths are mutually exclusive")
    if not n and not straight_widths:
        raise ValueError("either n or straight_widths should be provided")
    if n and not straight_widths and n % 2 == 0:
        raise ValueError(f"n={n} should be odd")

    straight_widths = straight_widths or ()
    rows = n or len(straight_widths)
    c = gf.Component("straight_heater_meander")
    straight_length = 0.002 * math.floor((length / rows) / 0.002 + 0.5)
    radius = radius or 10.0
    ports = {}

    if straight_widths:
        # Each row is a straight at its own width, tapered up to the route
        # cross-section at both ends.
        for row, straight_width in enumerate(straight_widths):
            section = gf.get_cross_section(cross_section, width=straight_width)
            _straight = gf.get_cell(straight)(
                length=straight_length - 2 * taper_length,
                cross_section=cross_section,
                width=straight_width,
            )
            taper_linear = gf.get_cell(taper_cross_section_linear)(
                cross_section1=section,
                cross_section2=cross_section,
                length=taper_length,
            )
            straight_with_tapers = gf.get_cell(extend_ports)(
                _straight, extension=taper_linear
            )
            straight_ref = c << straight_with_tapers
            straight_ref.y = row * spacing
            ports[f"o1_{row + 1}"] = straight_ref.ports["o1"]
            ports[f"o2_{row + 1}"] = straight_ref.ports["o2"]
    else:
        for row in range(rows):
            straight_ref = c << gf.get_cell(straight)(
                length=straight_length, cross_section=cross_section
            )
            straight_ref.y = row * spacing
            ports[f"o1_{row + 1}"] = straight_ref["o1"]
            ports[f"o2_{row + 1}"] = straight_ref["o2"]

    for row in range(1, rows, 2):
        extra_length = 3 * (rows - row - 1) / 2 * radius
        es1 = c << gf.get_cell(straight)(
            length=extra_length, cross_section=cross_section
        )
        es1.connect("o1", ports[f"o1_{row + 1}"])
        es2 = c << gf.get_cell(straight)(
            length=extra_length, cross_section=cross_section
        )
        es2.connect("o1", ports[f"o1_{row + 2}"])
        routing.route_single(
            c, es2["o2"], es1["o2"], radius=radius, cross_section=cross_section
        )

        extra_length = 3 * (row - 1) / 2 * radius
        es1 = c << gf.get_cell(straight)(
            length=extra_length, cross_section=cross_section
        )
        es1.connect("o1", ports[f"o2_{row + 1}"])
        es2 = c << gf.get_cell(straight)(
            length=extra_length, cross_section=cross_section
        )
        es2.connect("o1", ports[f"o2_{row}"])
        routing.route_single(
            c, es2["o2"], es1["o2"], radius=radius, cross_section=cross_section
        )

    straight1 = c << gf.get_cell(straight)(
        length=extension_length, cross_section=cross_section
    )
    straight2 = c << gf.get_cell(straight)(
        length=extension_length, cross_section=cross_section
    )
    straight1.connect("o2", ports["o1_1"])
    straight2.connect("o1", ports[f"o2_{rows}"])
    c.add_port("o1", port=straight1["o1"])
    c.add_port("o2", port=straight2["o2"])

    heater = None
    heater_cross_section = None
    if layer_heater:
        heater_cross_section = heater_metal(width=heater_width, layer=layer_heater)
        heater = c << gf.get_cell(straight)(
            length=straight_length, cross_section=heater_cross_section
        )
        # Align the ports: rows with tapers, or a custom `straight`, need not start at x=0.
        heater.move((ports["o1_1"].x - heater["o1"].x, spacing * (rows // 2)))

    if layer_heater and via_stack and heater is not None:
        via = gf.get_component(via_stack)
        dx = via.xsize / 2 + heater_taper_length
        via_stack_west = c << via
        via_stack_east = c << via
        via_stack_west.move((heater.xmin - dx, 0.0))
        via_stack_east.move((heater.xmax + dx, 0.0))
        if heater_taper_length and heater_cross_section is not None:
            tp = gf.get_cell(taper)(
                cross_section=heater_cross_section,
                port_types=("electrical", "electrical"),
                width1=via.ports["e1"].width,
                width2=heater_width,
                length=heater_taper_length,
            )
            taper1 = c << tp
            taper2 = c << tp
            taper1.connect("o2", heater["o1"])
            taper2.connect("o2", heater["o2"])
            via_stack_west.connect(
                "e3",
                taper1["o1"],
                allow_width_mismatch=True,
                allow_layer_mismatch=True,
                allow_type_mismatch=True,
            )
            via_stack_east.connect(
                "e1",
                taper2["o1"],
                allow_width_mismatch=True,
                allow_layer_mismatch=True,
                allow_type_mismatch=True,
            )

        def oriented(ref: gf.Instance, orientation: float) -> list[float]:
            if orientation < 0:
                return list(ref.ports)
            return [
                port
                for port in ref.ports
                if round(port.angle) % 360 == round(orientation) % 360
            ]

        c.add_ports(oriented(via_stack_west, port_orientation1), prefix="l_")
        c.add_ports(oriented(via_stack_east, port_orientation2), prefix="r_")

    for prefix in ("l_", "r_"):
        c.add_pin(
            prefix[0], [name for name in c.ports.names() if name.startswith(prefix)]
        )
    c.flatten()
    return c
