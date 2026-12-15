"""containers.add_fiber_array_optical_south_electrical_north: gdsfactory-compatible cells rebuilt with gdsfactory10."""

from typing import TypedDict, Unpack

import gdsfactory as gf
import gdsfactory.typings as gt
from gdsfactory import routing
from gdsfactory.component_functions.layers import get_layer
from gdsfactory.component_functions.xsections import strip

__all__ = [
    "AddFiberArrayOpticalSouthElectricalNorthOptions",
    "add_fiber_array_optical_south_electrical_north",
]


class AddFiberArrayOpticalSouthElectricalNorthOptions(TypedDict, total=False):
    """The `add_fiber_array` settings the cell forwards through `**kwargs`.

    gdsfactory9 takes a bare bag; gdsfactory10 declares the keys it takes, so the set is
    typed and discoverable.

    """

    gc_port_name: str
    select_ports: object
    start_straight_length: float
    end_straight_length: float
    mirror_grating_coupler: bool
    fanout_length: float
    bend: object
    straight: object
    excluded_ports: object


def add_fiber_array_optical_south_electrical_north(
    component: gt.ComponentSpecOrComponent = "straight_heater_metal",
    pad: gt.ComponentSpecOrComponent = "pad",
    grating_coupler: gt.ComponentSpecOrComponent = "grating_coupler_te",
    cross_section_metal: gf.cross_section.CrossSectionSpec = "metal_routing",
    with_loopback: bool = True,
    pad_pitch: float = 100.0,
    pitch: float = 127.0,
    pad_gc_spacing: float = 250.0,
    electrical_port_names: tuple[str, ...] | list[str] | None = (),
    electrical_port_orientation: float = 90.0,
    npads: int | None = 0,
    port_types_grating_couplers: list[str] | None = None,
    auto_taper_pads: bool = True,
    *,
    array: gt.ComponentSpecOrComponent,
    **kwargs: Unpack[AddFiberArrayOpticalSouthElectricalNorthOptions],
) -> gf.Component:
    """Returns a fiber array with Optical gratings on South and Electrical pads on North.

    This a test configuration for DC pads.

    Args:
        component: component spec to add fiber and pads.
        pad: pad spec.
        grating_coupler: grating coupler function.
        cross_section_metal: metal cross section.
        with_loopback: whether to add a loopback port.
        pad_pitch: spacing between pads.
        pitch: spacing between grating couplers.
        pad_gc_spacing: spacing between pads and grating couplers.
        electrical_port_names: list of electrical port names. Defaults to all.
        electrical_port_orientation: orientation of electrical ports. Defaults to 90.
        npads: number of pads. Defaults to one per electrical_port_names.
        port_types_grating_couplers: port types for grating couplers. Defaults to vertical TE, TM, and dual.
        auto_taper_pads: whether to add a taper to the pads.

    Keyword Args:
        layer_label: layer for settings label.
        measurement: measurement name.
        measurement_settings: measurement settings.
        analysis: analysis name.
        doe: Design of Experiment.
        anchor: anchor point for the label. Defaults to south-west "sw".             Valid options are: "n", "s", "e", "w", "ne", "nw", "se", "sw", "c".
        gc_port_name: grating coupler input port name.
        gc_port_labels: grating coupler list of labels.
        component_name: optional for the label.
        select_ports: function to select ports.
        cross_section: cross_section function.
        get_input_labels_function: function to get input labels. None skips labels.
        layer_label: optional layer for grating coupler label.
        bend: bend spec.
        straight: straight spec.
        taper: taper spec.
        get_input_label_text_loopback_function: function to get input label test.
        get_input_label_text_function: for labels.
        fanout_length: if None, automatic calculation of fanout length.
        max_y0_optical: in um.
        with_loopback: True, adds loopback structures.
        straight_separation: from edge to edge.
        list_port_labels: None, adds TM labels to port indices in this list.
        connected_port_list_ids: names of ports only for type 0 optical routing.
        nb_optical_ports_lines: number of grating coupler lines.
        force_manhattan: False
        excluded_ports: list of port names to exclude when adding gratings.
        grating_indices: list of grating coupler indices.
        routing_straight: function to route.
        routing_method: route_bundle.
        gc_rotation: fiber coupler rotation in degrees. Defaults to -90.
        input_port_indexes: to connect.

    Notes:
        An optical fiber array on the south and electrical pads on the north, as
        gdsfactory9's container of the same name.
    """

    pad = gf.get_component(pad)

    c = gf.Component("add_fiber_array_optical_south_electrical_north")
    comp = gf.get_component(component)
    if callable(cross_section_metal):
        cross_section_metal = cross_section_metal()
    if isinstance(cross_section_metal, str):
        cross_section_metal = gf.get_cross_section(cross_section_metal)
    r = c << routing.add_fiber_array(
        component=comp,
        grating_coupler=grating_coupler,
        with_loopback=with_loopback,
        pitch=pitch,
        cross_section=strip(),
        **kwargs,
    )

    def electrical(port: gf.Port) -> bool:
        # An electrical port is one of the electrical domain, or an unspecified
        # builtin rect that is not on the waveguide layer.
        if port.domain != "unspecified":
            return port.domain == "electrical"
        name = port.cross_section_name
        return (
            name.startswith("gdsf.builtin.")
            and f"layer={get_layer('WG')[0]}," not in name
        )

    # gdsfactory9 resolves `None` to `gf.CONF.port_types_grating_couplers`; gdsfactory10 has
    # no global config, so the same default list is spelled here. A gdsfactory10
    # grating-coupler port carries its cross-section's domain unless it sets a
    # legacy type (gdsfactory9 tags them `vertical_te`/`vertical_tm`/
    # `vertical_dual`), so a plain optical or unspecified non-electrical port is
    # kept and a typed one is filtered as gdsfactory9 does.
    port_types_grating_couplers = port_types_grating_couplers or (
        "vertical_te",
        "vertical_tm",
        "vertical_dual",
    )
    c.add_ports(
        [
            port
            for port in r.ports
            if not electrical(port)
            and (
                port.port_type in ("unspecified", "optical")
                or port.port_type in port_types_grating_couplers
            )
        ]
    )

    electrical_ports = [
        port
        for port in r.ports
        if electrical(port)
        and round(port.angle) % 360 == round(electrical_port_orientation) % 360
    ]
    names = list(electrical_port_names) or [port.name for port in electrical_ports]
    npads = npads or len(names)
    pads = c << gf.get_cell(array)(component=pad, columns=npads, column_pitch=pad_pitch)
    pads.x = r.x
    pads.ymin = r.ymin + pad_gc_spacing

    ports1 = [r[name] for name in names][:npads]
    ports2 = [port for port in pads.ports if round(port.angle) % 360 == 270][:npads]
    routing.route_bundle_electrical(
        c,
        ports1=ports1,
        ports2=ports2,
        cross_section=cross_section_metal,
        sort_ports=True,
        auto_taper=auto_taper_pads,
        taper="taper",
    )
    c.add_ports(ports2)
    for port in ports2:
        c.add_pin(port.name, [port.name])
    return c
