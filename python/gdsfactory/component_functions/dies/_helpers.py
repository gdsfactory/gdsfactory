"""dies._helpers: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import gdsfactory as gf
import gdsfactory.typings as gt
from gdsfactory.component_functions._geometry import auto_rename_ports


def _die_with_pads(
    name: str,
    floorplan: gf.Component,
    size_x: float,
    size_y: float,
    ngratings: int,
    npads: int,
    grating_pitch: float,
    pad_pitch: float,
    grating_coupler: "gt.ComponentSpecOrComponent",
    cross_section: gf.cross_section.CrossSectionSpec,
    pad_component: gt.ComponentSpecOrComponent,
    edge_to_pad_distance: float,
    edge_to_grating_distance: float,
    with_loopback: bool,
    loopback_radius: float | None,
    pad_port_name_top: str,
    pad_port_name_bot: str,
    *,
    grating_coupler_array: gt.ComponentSpecOrComponent,
) -> gf.Component:
    """A floorplan with a `grating_coupler_array` on each side and pads north and
    south, the ports renamed as gdsfactory9's `auto_rename_ports`."""
    c = gf.Component(name)
    frame = c << floorplan
    frame.x = 0.0
    frame.y = 0.0

    optical = []
    if grating_coupler:
        gca = gf.get_cell(grating_coupler_array)(
            n=ngratings,
            pitch=grating_pitch,
            with_loopback=with_loopback,
            grating_coupler=grating_coupler,
            cross_section=cross_section,
            radius=loopback_radius,
        )
        left = c << gca
        left.rotate(-90.0)
        left.xmin = -size_x / 2 + edge_to_grating_distance
        left.y = frame.y
        c.add_ports(left.ports, prefix="W")
        optical += [f"W{port.name}" for port in left.ports]
        right = c << gca
        right.rotate(90.0)
        right.xmax = size_x / 2 - edge_to_grating_distance
        right.y = frame.y
        c.add_ports(right.ports, prefix="E")
        optical += [f"E{port.name}" for port in right.ports]

    pad_component = (
        pad_component
        if isinstance(pad_component, gf.Component)
        else gf.get_component(pad_component)
    )
    electrical = []
    x0 = -npads * pad_pitch / 2 + edge_to_pad_distance
    for i in range(npads):
        ref = c << pad_component
        ref.xmin = x0 + i * pad_pitch
        ref.ymax = size_y / 2 - edge_to_pad_distance
        c.add_port(f"N{i}", port=ref[pad_port_name_top])
        electrical.append(f"N{i}")
    x0 = -npads * pad_pitch / 2 + edge_to_pad_distance
    for i in range(npads):
        ref = c << pad_component
        ref.xmin = x0 + i * pad_pitch
        ref.ymin = -size_y / 2 + edge_to_pad_distance
        c.add_port(f"S{i}", port=ref[pad_port_name_bot])
        electrical.append(f"S{i}")

    mapping = auto_rename_ports(c, optical, electrical)
    for old in electrical:
        c.add_pin(old, [mapping[old]])
    return c
