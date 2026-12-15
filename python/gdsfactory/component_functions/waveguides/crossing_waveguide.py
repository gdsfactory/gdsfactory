"""waveguides.crossing_waveguide: gdsfactory-compatible cells rebuilt with gdsfactory10."""

from typing import Any

import gdsfactory as gf
import gdsfactory.typings as gt
from gdsfactory.component_functions.layers import get_layer
from gdsfactory.component_functions.tapers._helpers import core

__all__ = [
    "crossing",
    "crossing45",
    "crossing_arm",
    "crossing_etched",
    "crossing_linear_taper",
]


def _crossing_ports(
    component: gf.Component, half: Any, cross_section: gf.cross_section.CrossSectionSpec
) -> None:
    """The four ports of a crossing `half` from the centre, named clockwise:
    `o1` west, `o2` north, `o3` east, `o4` south."""
    for name, x, y, angle in (
        ("o1", -half, 0, 180),
        ("o2", 0, half, 90),
        ("o3", half, 0, 0),
        ("o4", 0, -half, 270),
    ):
        component.add_port(name, x, y, angle, cross_section)


def _arms(component: gf.Component, arm: Any) -> None:
    """Four `arm`s turned a quarter apart, each one's `o2` a port of the
    crossing, named clockwise: `o1` west, `o2` north, `o3` east, `o4` south."""
    arms = {angle: (component << arm).rotate(angle) for angle in (0, 90, 180, 270)}
    for name, angle in (("o1", 180), ("o2", 90), ("o3", 0), ("o4", 270)):
        component.add_port(name, port=arms[angle]["o2"])


def crossing_arm(
    r1: float = 3.0,
    r2: float = 1.1,
    w: float = 1.2,
    L: float = 3.4,
    layer_slab: gt.LayerSpec = "SLAB150",
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
    *,
    ellipse: gt.ComponentSpecOrComponent,
) -> gf.Component:
    """Returns crossing arm.

    Args:
        r1: ellipse radius1.
        r2: ellipse radius2.
        w: width in um.
        L: length in um.
        layer_slab: for the shallow etch.
        cross_section: spec.

    Notes:
        One arm of a crossing: an elliptical slab pad under a core that widens
        to `w` at the centre.
    """
    cross_section = gf.get_cross_section(cross_section)
    c = gf.Component("crossing_arm")
    c << gf.get_cell(ellipse)(radii=(r1, r2), layer=layer_slab)
    layer, width = core(cross_section)
    a = round(L + w / 2, 3)
    h = width / 2
    c.add_polygon(
        [
            (-a, h),
            (-w / 2, w / 2),
            (w / 2, w / 2),
            (a, h),
            (a, -h),
            (w / 2, -w / 2),
            (-w / 2, -w / 2),
            (-a, -h),
        ],
        layer,
    )
    c.add_port("o1", -a, 0, 180, cross_section)
    c.add_port("o2", a, 0, 0, cross_section)
    return c


def crossing(arm: gt.ComponentSpecOrComponent = "crossing_arm") -> gf.Component:
    """Waveguide crossing.

    Args:
        arm: arm spec.

    Notes:
        A waveguide crossing: four `arm`s turned a quarter apart.
    """
    c = gf.Component("crossing")
    _arms(c, gf.get_component(arm))
    # gdsfactory flattens here, so the netlist records no instances.
    c.flatten()
    return c


def crossing_etched(
    width: float = 0.5,
    r1: float = 3.0,
    r2: float = 1.1,
    w: float = 1.2,
    L: float = 3.4,
    layer_wg: gt.LayerSpec = "WG",
    layer_slab: gt.LayerSpec = "SLAB150",
    *,
    ellipse: gt.ComponentSpecOrComponent,
) -> gf.Component:
    """Waveguide crossing.

    Full crossing has to be on WG layer (to start with a 220nm slab).
    Then we etch the ellipses down to 150nm slabs and we keep linear taper at 220nm.

    Args:
        width: input waveguides width.
        r1: radii.
        r2: radii.
        w: wide width.
        L: length.
        layer_wg: waveguide layer.
        layer_slab: shallow etch layer.

    Notes:
        A crossing drawn on one layer: two crossed ellipses and a cross-shaped
        taper.
    """
    get_layer(layer_slab)
    c = gf.Component("crossing_etched")
    c << gf.get_cell(ellipse)(radii=(r1, r2), layer=layer_wg)
    c << gf.get_cell(ellipse)(radii=(r2, r1), layer=layer_wg)
    a = L + w / 2
    h = width / 2
    layer = get_layer(layer_wg)
    c.add_polygon(
        [
            (-a, h),
            (-w / 2, w / 2),
            (-h, a),
            (h, a),
            (w / 2, w / 2),
            (a, h),
            (a, -h),
            (w / 2, -w / 2),
            (h, -a),
            (-h, -a),
            (-w / 2, -w / 2),
            (-a, -h),
        ],
        layer,
    )
    _crossing_ports(c, a, gf.rect(layer, width))
    # gdsfactory flattens here, so the netlist records no instances.
    c.flatten()
    return c


def crossing_linear_taper(
    width1: float = 2.5,
    width2: float = 0.5,
    length: float = 3.0,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
    taper: gt.ComponentSpecOrComponent = "taper",
) -> gf.Component:
    """Returns Crossing based on a taper.

    The default is a dummy taper.

    Args:
        width1: input width.
        width2: output width.
        length: taper length.
        cross_section: cross_section spec.
        taper: taper spec.

    Notes:
        A crossing of four `taper`s, `width1` at the centre and `width2` at the
        ports.
    """
    cross_section = gf.get_cross_section(cross_section)
    c = gf.Component("crossing_linear_taper")
    _arms(
        c,
        gf.get_cell(taper)(
            length=length, width1=width1, width2=width2, cross_section=cross_section
        ),
    )
    # gdsfactory flattens here, so the netlist records no instances.
    c.flatten()
    return c


def crossing45(
    crossing: gt.ComponentSpecOrComponent = "crossing",
    port_spacing: float = 40.0,
    dx: float = 0.0,
    alpha: float = 0.08,
    npoints: int = 101,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
    cross_section_bends: gf.cross_section.CrossSectionSpec = "strip",
    *,
    bezier: gt.ComponentSpecOrComponent,
) -> gf.Component:
    r"""Returns 45deg crossing with bends.

    Args:
        crossing: crossing function.
        port_spacing: target I/O port spacing.
        dx: target length.
        alpha: optimization parameter. diminish it for tight bends,
        npoints:
        cross_section:
        cross_section_bends:

          increase it if raises assertion angle errors
        npoints: number of points.
        cross_section: cross_section spec.
        cross_section_bends: cross_section spec.


    The 45 Degree crossing CANNOT be kept as an SRef since
    we only allow for multiples of 90Deg rotations in SRef.

    ```text
        ----   ----
            \ /
             X
            / \
        ---    ----
    ```

    Notes:
        A 45-degree crossing with Bezier bends, as gdsfactory9's `crossing45`
        (the crossing is placed off-grid at 45 degrees).
    """
    cross_section = gf.get_cross_section(cross_section)
    cross_section_bends = gf.get_cross_section(cross_section_bends)
    from gdsfactory.component_functions.bends._helpers import (
        find_min_curv_bezier_control_points,
    )

    crossing_component = gf.get_component(crossing)
    c = gf.Component("crossing45")
    x = c.add_ref(crossing_component)
    x.rotate(45.0)

    dx = dx or port_spacing
    dy = port_spacing / 2
    control_points = find_min_curv_bezier_control_points(
        x.ports["o3"].center, (dx, dy), 45.0, 0.0, npoints=npoints, alpha=alpha
    )

    bend = gf.get_cell(bezier)(
        control_points=control_points,
        start_angle=45.0,
        end_angle=0.0,
        npoints=npoints,
        cross_section=cross_section_bends,
    )
    b_tr = c.add_ref(bend)
    b_tl = c.add_ref(bend)
    b_bl = c.add_ref(bend)
    b_br = c.add_ref(bend)
    b_tr.connect("o2", x.ports["o3"], mirror=True)
    b_tl.connect("o2", x.ports["o1"], mirror=True)
    b_bl.connect("o2", x.ports["o4"])
    b_br.connect("o2", x.ports["o2"])

    c.add_port("o1", port=b_bl["o1"])
    c.add_port("o2", port=b_tl["o1"])
    c.add_port("o3", port=b_tr["o1"])
    c.add_port("o4", port=b_br["o1"])
    return c
