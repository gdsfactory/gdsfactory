"""dies.die_with_pads: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import gdsfactory as gf
import gdsfactory.typings as gt
from gdsfactory.component_functions.dies._helpers import _die_with_pads

__all__ = ["die_with_pads"]


def die_with_pads(
    size: tuple[float, float] = (11470.0, 4900.0),
    ngratings: int = 14,
    npads: int = 31,
    grating_pitch: float = 250.0,
    pad_pitch: float = 300.0,
    grating_coupler: gt.ComponentSpecOrComponent = "grating_coupler_te",
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
    pad: gt.ComponentSpecOrComponent = "pad",
    layer_floorplan: gt.LayerSpec = "FLOORPLAN",
    edge_to_pad_distance: float = 150.0,
    edge_to_grating_distance: float = 150.0,
    with_loopback: bool = True,
    loopback_radius: float | None = 0.0,
    pad_port_name_top: str = "e4",
    pad_port_name_bot: str = "e2",
    *,
    grating_coupler_array: gt.ComponentSpecOrComponent,
    rectangle: gt.ComponentSpecOrComponent,
) -> gf.Component:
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
