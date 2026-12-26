"""grating_couplers.grating_coupler_array: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import gdsfactory as gf
import gdsfactory.routing as routing
import gdsfactory.typings as gt
from gdsfactory.routing.auto_taper import add_auto_tapers

__all__ = ["grating_coupler_array"]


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
    cross_section = gf.get_cross_section(cross_section)
    c = gf.Component("grating_coupler_array")
    gc = gf.get_component(grating_coupler)
    if mirror_grating_coupler:
        gc = gf.functions.mirror(gc)

    ports = {}
    for i in range(n):
        ref = c << gc
        ref.rotate(rotation)
        ref.x = (i - (n - 1) / 2) * pitch if centered else i * pitch
        ports[f"o{i}"] = ref.ports[port_name]
        if not with_loopback or i not in [0, n - 1]:
            c.add_port(f"o{i}", port=ref.ports[port_name])

    if with_loopback:
        if rotation != -90:
            raise ValueError(
                f"with_loopback works only with rotation = -90, got {rotation=}"
            )
        if n < 2:
            raise ValueError("with_loopback needs at least two grating couplers")
        if not radius:
            radius = 10.0
        # The loop is planned between the wide ends of the tapers, which would
        # otherwise take up its first and last legs.
        port0, port1 = add_auto_tapers(
            c, [ports["o0"], ports[f"o{n - 1}"]], cross_section
        )
        d_loop = straight_to_grating_spacing + max(gc.ysize, gc.xsize) + radius
        waypoints = routing.route_loopback(port0, port1, radius, d_loop=d_loop)
        routing.route_single(
            c,
            port0,
            port1,
            waypoints=waypoints,
            cross_section=cross_section,
            radius=radius,
            bend=bend,
        )
    return c
