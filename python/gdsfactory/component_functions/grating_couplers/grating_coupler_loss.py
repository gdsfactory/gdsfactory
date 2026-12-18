"""grating_couplers.grating_coupler_loss: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import gdsfactory as gf
import gdsfactory.routing as routing
import gdsfactory.typings as gt

__all__ = ["grating_coupler_loss"]


def grating_coupler_loss(
    pitch: float = 127.0,
    grating_coupler: gt.ComponentSpecOrComponent = "grating_coupler_elliptical_trenches",
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
    port_name: str = "o1",
    rotation: float = -90,
    nfibers: int = 10,
    grating_coupler_spacing: float = 5.0,
) -> gf.Component:
    """Grating coupler test structure for de-embeding fiber array.

    Connects channel 1->3, 1->5 ... 1->nfibers with grating couplers.

    Only odd channels are connected to the grating couplers as even channels in the align_tree.

    Args:
        pitch: um.
        grating_coupler: spec.
        cross_section: spec.
        port_name: for the grating_coupler port.
        rotation: degrees.
        nfibers: number of fibers to connect.
        grating_coupler_spacing: um.

    Notes:
        A de-embedding structure: each odd channel is joined to the first by a
        route between its two grating couplers.
    """
    cross_section = gf.get_cross_section(cross_section)
    gc = gf.get_component(grating_coupler)
    c = gf.Component("grating_coupler_loss")
    xmin = 0.0
    for i in range(2, nfibers - 1, 2):
        g1 = c << gc
        g1.rotate(rotation)
        g1.x = xmin

        g2 = c << gc
        g2.rotate(rotation)
        g2.x = xmin + i * pitch

        routing.route_bundle(
            c,
            g1[port_name],
            g2[port_name],
            start_straight_length=40.0,
            cross_section=cross_section,
        )

        xmin = g2.xmax + grating_coupler_spacing + gc.xsize / 2
    return c
