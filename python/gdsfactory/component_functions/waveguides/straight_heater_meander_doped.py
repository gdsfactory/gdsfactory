"""waveguides.straight_heater_meander_doped: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import math
from collections.abc import Sequence

import gdsfactory as gf
import gdsfactory.typings as gt
from gdsfactory.component_functions.layers import get_layer
from gdsfactory.component_functions.xsections import strip

__all__ = ["straight_heater_meander_doped"]


def straight_heater_meander_doped(
    length: float = 300.0,
    spacing: float = 2.0,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
    heater_width: float = 1.5,
    extension_length: float = 15.0,
    layers_doping: tuple[str, ...] = ("P", "PP", "PPP"),
    radius: float = 5.0,
    via_stack: gt.ComponentSpecOrComponent = "via_stack_heater_meander_doped",
    port_orientation1: float | None = -1.0,
    port_orientation2: float | None = -1.0,
    straight_widths: Sequence[float] = (0.8, 0.9, 0.8),
    taper_length: float = 10.0,
    *,
    straight: gt.ComponentSpecOrComponent,
    taper_cross_section_linear: gt.ComponentSpecOrComponent,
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
        layers_doping: doping layers to be used for heater.
        radius: for the meander bends.
        via_stack: for the heater to via_stack metal.
        port_orientation1: in degrees. None adds all orientations.
        port_orientation2: in degrees. None adds all orientations.
        straight_widths: width of the straight sections.
        taper_length: from the cross_section.

    Notes:
        A doped meander heater: three straights of `straight_widths`, each tapered
        to the profile and looped back, over a doped heater with a via stack at each end.
    """
    cross_section = gf.get_cross_section(cross_section)
    import gdsfactory.routing as routing

    def snap2(value: float) -> float:
        return 0.002 * math.floor(value / 0.002 + 0.5)

    rows = len(straight_widths)
    layer, width = cross_section.layer, cross_section.width
    c = gf.Component("straight_heater_meander_doped")

    # gdsfactory gets the straight length from the dummy loopback's route length
    # (`area / width`, its `route.length`).
    dummy = gf.Component("_heater_meander_dummy")
    routing.route_single(
        dummy,
        (0, 0, 0.0),
        (0, spacing, 0.0),
        radius=radius,
        cross_section=cross_section,
    )
    dummy.flatten()
    straight_length = snap2((length - (rows - 1) * dummy.area(layer) / width) / rows)
    if straight_length - 2 * taper_length <= 0:
        raise ValueError("straight_length - 2 * taper_length <= 0")

    straight_factory = gf.get_cell(straight)
    straight_components: dict[tuple[float, object], gf.Component] = {}
    profiles: dict[float, object] = {}

    def straight_cell(length: float, xs: object) -> gf.Component:
        key = (length, id(xs))
        component = straight_components.get(key)
        if component is None:
            component = straight_components[key] = straight_factory(
                length=length, cross_section=xs
            )
        return component

    def width_profile(width: float) -> object:
        profile = profiles.get(width)
        if profile is None:
            profile = profiles[width] = strip(width=width)
        return profile

    ports = {}
    for row, straight_width in enumerate(straight_widths):
        cross_section1 = width_profile(straight_width)
        _straight = c << straight_cell(
            straight_length - 2 * taper_length, cross_section1
        )
        _straight.y = row * spacing if row < rows // 2 else (row + 1) * spacing
        taper = gf.get_cell(taper_cross_section_linear)(
            cross_section1=cross_section1,
            cross_section2=cross_section,
            length=taper_length,
        )
        taper_left = c << taper
        taper_left.connect("o1", _straight["o1"])
        taper_right = c << taper
        taper_right.connect("o1", _straight["o2"])
        ports[f"o1_{row + 1}"] = taper_left["o2"]
        ports[f"o2_{row + 1}"] = taper_right["o2"]

    for row in range(1, rows, 2):
        extra_length = 3 * (rows - row - 1) / 2 * radius
        es_straight = straight_cell(extra_length, cross_section)
        es1 = c << es_straight
        es1.connect("o1", ports[f"o1_{row + 1}"])
        es2 = c << es_straight
        es2.connect("o1", ports[f"o1_{row + 2}"])
        routing.route_single(
            c, es2["o2"], es1["o2"], radius=radius, cross_section=cross_section
        )

        extra_length = 3 * (row - 1) / 2 * radius
        es_straight = straight_cell(extra_length, cross_section)
        es1 = c << es_straight
        es1.connect("o1", ports[f"o2_{row + 1}"])
        es2 = c << es_straight
        es2.connect("o1", ports[f"o2_{row}"])
        routing.route_single(
            c, es2["o2"], es1["o2"], radius=radius, cross_section=cross_section
        )

    extension = straight_cell(extension_length, cross_section)
    straight1 = c << extension
    straight2 = c << extension
    straight1.connect("o2", ports["o1_1"])
    straight2.connect("o1", ports[f"o2_{rows}"])
    c.add_port("o1", port=straight1["o1"])
    c.add_port("o2", port=straight2["o2"])

    if layers_doping:
        bands = [(get_layer("WG"), -heater_width / 2, heater_width / 2)]
        bands += [
            (get_layer(name), -heater_width / 2, heater_width / 2)
            for name in layers_doping
        ]
        heater_y = spacing * (rows // 2)
        gf.extrude(
            c,
            gf.CrossSection("heater_doped", bands),
            [(0.0, heater_y), (straight_length, heater_y)],
            ports=("heat_e1", "heat_e2"),
        )

        via = gf.get_component(via_stack)
        via_stack_west = c << via
        via_stack_east = c << via
        via_stack_west.connect(
            "e3",
            c.ports["heat_e1"],
            allow_layer_mismatch=True,
            allow_width_mismatch=True,
        )
        via_stack_east.connect(
            "e1",
            c.ports["heat_e2"],
            allow_layer_mismatch=True,
            allow_width_mismatch=True,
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

    keep = [port for port in c.ports if port.name not in ("heat_e1", "heat_e2")]
    c.clear_ports()
    for port in keep:
        c.add_port(port.name, port=port)

    for prefix in ("l_", "r_"):
        c.add_pin(
            prefix[0], [name for name in c.ports.names() if name.startswith(prefix)]
        )
    c.flatten()
    return c
