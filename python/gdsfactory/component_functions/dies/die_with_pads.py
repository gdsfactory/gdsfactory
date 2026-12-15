"""dies.die_with_pads: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import gdsfactory as gf

from gdsfactory.component_functions.dies._helpers import _die_with_pads
from gdsfactory.component_functions.pads.pad import pad
from gdsfactory.component_functions.shapes.rectangle import rectangle
from gdsfactory.component_functions.xsections import strip


def die_with_pads(
    size=(11470.0, 4900.0),
    ngratings=14,
    npads=31,
    grating_pitch=250.0,
    pad_pitch=300.0,
    grating_coupler="grating_coupler_te",
    cross_section="strip",
    pad="pad",
    layer_floorplan="FLOORPLAN",
    edge_to_pad_distance=150.0,
    edge_to_grating_distance=150.0,
    with_loopback=True,
    loopback_radius=0.0,
    pad_port_name_top="e4",
    pad_port_name_bot="e2",
    *,
    grating_coupler_array,
    rectangle,
):
    """A die with grating couplers and pads.

    Args:
        size: the size of the die, in um.
        ngratings: the number of grating couplers.
        npads: the number of pads.
        grating_pitch: the pitch of the grating couplers, in um.
        pad_pitch: the pitch of the pads, in um.
        grating_coupler: the grating coupler component.
        cross_section: the cross section.
        pad: the pad component.
        layer_floorplan: the layer of the floorplan.
        edge_to_pad_distance: the distance from the edge to the pads, in um.
        edge_to_grating_distance: the distance from the edge to the grating couplers, in um.
        with_loopback: if True, adds a loopback between edge GCs. Only works for rotation = 90 for now.
        loopback_radius: optional radius for loopback.
        pad_port_name_top: name of the pad port name at the btop facing south.
        pad_port_name_bot: name of the pad port name at the bottom facing north.

    Notes:
        A die with grating couplers and pads, as gdsfactory9's `die_with_pads`.
    """
    cross_section = gf.get_cross_section(cross_section)
    size_x, size_y = size
    pad = gf.get_component(pad)

    floorplan = gf.get_cell(rectangle)(
        size=(size_x, size_y), layer=layer_floorplan, centered=True
    )
    return _die_with_pads(
        "die_with_pads",
        floorplan,
        size_x,
        size_y,
        ngratings,
        npads,
        grating_pitch,
        pad_pitch,
        grating_coupler,
        cross_section,
        pad,
        edge_to_pad_distance,
        edge_to_grating_distance,
        with_loopback,
        loopback_radius,
        pad_port_name_top,
        pad_port_name_bot,
        grating_coupler_array=grating_coupler_array,
    )
