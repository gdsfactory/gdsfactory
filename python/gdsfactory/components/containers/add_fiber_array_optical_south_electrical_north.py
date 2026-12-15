from typing import Unpack

import gdsfactory as gf
import gdsfactory.component_functions as cf
import gdsfactory.typings as gt
from gdsfactory.component_functions.containers.add_fiber_array_optical_south_electrical_north import (
    AddFiberArrayOpticalSouthElectricalNorthOptions,
)

__all__ = ["add_fiber_array_optical_south_electrical_north"]


@gf.cell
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
    return cf.add_fiber_array_optical_south_electrical_north(
        component=component,
        pad=pad,
        grating_coupler=grating_coupler,
        cross_section_metal=cross_section_metal,
        with_loopback=with_loopback,
        pad_pitch=pad_pitch,
        pitch=pitch,
        pad_gc_spacing=pad_gc_spacing,
        electrical_port_names=electrical_port_names,
        electrical_port_orientation=electrical_port_orientation,
        npads=npads,
        port_types_grating_couplers=port_types_grating_couplers,
        auto_taper_pads=auto_taper_pads,
        array="array",
        **kwargs,
    )
