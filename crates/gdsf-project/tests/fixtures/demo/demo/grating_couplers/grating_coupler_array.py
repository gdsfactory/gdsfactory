import gdsfactory as gf
from gdsfactory import routing
from gdsfactory.component_functions.xsections import strip
import gdsfactory.component_functions as cf


@gf.cell(symbol="grating-coupler-array")
def grating_coupler_array(
    grating_coupler="grating_coupler_elliptical",
    pitch=127.0,
    n=6,
    port_name="o1",
    rotation=-90,
    with_loopback=False,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
    straight_to_grating_spacing=10.0,
    centered=True,
    radius=0.0,
    bend="bend_euler",
    mirror_grating_coupler=False,
):
    """Array of grating couplers.

    Args:
        grating_coupler: ComponentSpec.
        pitch: x spacing.
        n: number of grating couplers.
        port_name: port name.
        rotation: rotation angle for each reference.
        with_loopback: if True, adds a loopback between edge GCs. Only works for rotation = 90 for now.
        cross_section: cross_section for the routing.
        straight_to_grating_spacing: spacing between the last grating coupler and the loopback.
        centered: if True, centers the array around the origin.
        radius: optional radius for routing the loopback.
        bend: ComponentSpec for the bend used in the loopback.
        mirror_grating_coupler: if True, mirrors the grating coupler.

    Notes:
        A row of grating couplers, `pitch` apart, each rotated `rotation`; with
        `with_loopback`, the two edge couplers are joined by a loopback route.
    """
    return cf.grating_coupler_array(
        grating_coupler=grating_coupler,
        pitch=pitch,
        n=n,
        port_name=port_name,
        rotation=rotation,
        with_loopback=with_loopback,
        cross_section=cross_section,
        straight_to_grating_spacing=straight_to_grating_spacing,
        centered=centered,
        radius=radius,
        bend=bend,
        mirror_grating_coupler=mirror_grating_coupler,
    )
