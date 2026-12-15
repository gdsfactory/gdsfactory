import gdsfactory as gf
import gdsfactory.component_functions as cf
import gdsfactory.typings as gt

__all__ = ["grating_coupler_loss"]


@gf.cell(symbol="grating-loss")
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
    return cf.grating_coupler_loss(
        pitch=pitch,
        grating_coupler=grating_coupler,
        cross_section=cross_section,
        port_name=port_name,
        rotation=rotation,
        nfibers=nfibers,
        grating_coupler_spacing=grating_coupler_spacing,
    )
