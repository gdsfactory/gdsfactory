"""grating_couplers.grating_coupler_array: gdsfactory-compatible cells rebuilt with gdsfactory10."""


import gdsfactory as gf
from gdsfactory import routing

from gdsfactory.component_functions.xsections import strip


def grating_coupler_array(grating_coupler="grating_coupler_elliptical", pitch=127.0, n=6,
                         port_name="o1", rotation=-90, with_loopback=False,
                         cross_section="strip", straight_to_grating_spacing=10.0,
                         centered=True, radius=0.0, bend="bend_euler",
                         mirror_grating_coupler=False):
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
            raise ValueError(f"with_loopback works only with rotation = -90, got {rotation=}")
        if not radius:
            radius = 10.0
        if not radius:
            raise ValueError(
                "radius must be set in the cross_section or given explicitly"
            )
        port0 = ports["o0"]
        port1 = ports[f"o{n - 1}"]
        d_loop = straight_to_grating_spacing + max(gc.ysize, gc.xsize) + radius
        waypoints = routing.route_loopback(port0, port1, radius, d_loop=d_loop)
        routing.route_single(c, port0, port1, waypoints=waypoints,
                            cross_section=cross_section, radius=radius, bend=bend)
    return c
