import gdsfactory as gf
import gdsfactory.component_functions as cf
import gdsfactory.typings as gt

__all__ = ["grating_coupler_array"]


@gf.cell(symbol="grating-coupler-array")
def grating_coupler_array(
    grating_coupler: gt.ComponentSpecOrComponent = "grating_coupler_elliptical",
    pitch: float = 127.0,
    n: int = 6,
    port_name: str = "o1",
    rotation: int = -90,
    with_loopback: bool = False,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
    straight_to_grating_spacing: float = 10.0,
    centered: bool = True,
    radius: float | None = 0.0,
    bend: gt.ComponentSpecOrComponent = "bend_euler",
    mirror_grating_coupler: bool = False,
) -> gf.Component:
    """Array of grating couplers.

    Args:
        grating_coupler: ComponentSpec.
        pitch: x spacing.
        n: number of grating couplers.
        port_name: port name.
        rotation: rotation angle for each reference.
        with_loopback: if True, adds a loopback between edge GCs. Requires rotation = -90 and n >= 2.
        cross_section: cross_section for the routing.
        straight_to_grating_spacing: spacing between the last grating coupler and the loopback.
        centered: if True, centers the array around the origin.
        radius: loopback bend radius in microns. Zero selects 10 µm.
        bend: ComponentSpec for the bend used in the loopback.
        mirror_grating_coupler: if True, mirrors the grating coupler.

    Notes:
        A row of grating couplers, `pitch` apart, each rotated `rotation`; with
        `with_loopback`, the two edge couplers are joined by a loopback route.
        The loopback needs `rotation = -90` and at least two couplers.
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
