"""rings.ring_heater: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import gdsfactory as gf
import gdsfactory.typings as gt
from gdsfactory.component_functions.xsections import (
    heater_metal,
    strip_heater_metal,
)

__all__ = ["ring_double_heater", "ring_single_heater"]


def _ring_double_heater(
    name: str,
    gap: float,
    gap_top: float | None,
    gap_bot: float | None,
    radius: float | None,
    length_x: float,
    length_y: float,
    coupler_ring: gt.ComponentSpecOrComponent,
    coupler_ring_top: gt.ComponentSpecOrComponent | None,
    straight: gt.ComponentSpecOrComponent,
    bend: gt.ComponentSpecOrComponent,
    cross_section_heater: gf.cross_section.CrossSectionSpec,
    cross_section_waveguide_heater: gf.cross_section.CrossSectionSpec,
    cross_section: gf.cross_section.CrossSectionSpec,
    via_stack: gt.ComponentSpecOrComponent,
    port_orientation: float | None,
    via_stack_offset: tuple[float, float],
    via_stack_size: tuple[float, float] | None,
    with_drop: bool,
    length_extension: float | None,
    length_extension_top: float | None,
    length_extension_bot: float | None,
) -> gf.Component:
    """gdsfactory9's `ring_double_heater`, with each coupler's bends drawn with
    `cross_section_waveguide_heater` over a `cross_section` bus, a
    `cross_section_heater` straight over the top coupler, and a `via_stack` at
    each side (its ports filtered by `port_orientation`)."""
    gap_top = gap_top or gap
    gap_bot = gap_bot or gap
    coupler_ring_top = coupler_ring_top or coupler_ring
    if length_extension_bot is None:
        length_extension_bot = length_extension
    if length_extension_top is None:
        length_extension_top = length_extension
    cross_section = gf.get_cross_section(cross_section)
    heater = gf.get_cross_section(cross_section_heater)
    waveguide_heater = gf.get_cross_section(cross_section_waveguide_heater)
    c = gf.Component(name)
    cb = c << gf.get_component(
        coupler_ring,
        gap=gap_bot,
        radius=radius,
        length_x=length_x,
        bend=bend,
        straight=straight,
        length_extension=length_extension_bot,
        cross_section=cross_section,
        cross_section_bend=waveguide_heater,
    )
    sl = c << gf.get_component(
        straight, length=length_y, cross_section=waveguide_heater
    )
    sr = c << gf.get_component(
        straight, length=length_y, cross_section=waveguide_heater
    )
    c.add_port("o1", port=cb["o1"])
    c.add_port("o2", port=cb["o4"])
    if with_drop:
        ct = c << gf.get_component(
            coupler_ring_top,
            gap=gap_top,
            radius=radius,
            length_x=length_x,
            bend=bend,
            straight=straight,
            length_extension=length_extension_top,
            cross_section=cross_section,
            cross_section_bend=waveguide_heater,
        )
        sl.connect("o1", cb["o2"])
        ct.connect("o3", sl["o2"])
        sr.connect("o2", ct["o2"])
        c.add_port("o3", port=ct["o4"])
        c.add_port("o4", port=ct["o1"])
        heater_top = c << gf.get_component(
            straight, length=length_x, cross_section=heater
        )
        heater_top.connect("o1", ct["e1"])
    else:
        straight_top = c << gf.get_component(
            straight, length=length_x, cross_section=waveguide_heater
        )
        bend_component = gf.get_component(
            bend, radius=radius, cross_section=waveguide_heater
        )
        bl = c << bend_component
        br = c << bend_component
        sl.connect("o1", cb["o2"])
        bl.connect("o2", sl["o2"])
        straight_top.connect("o2", bl["o1"])
        br.connect("o2", straight_top["o1"])
        sr.connect("o1", br["o1"])
        sr.connect("o2", cb["o3"])
    if via_stack_size:
        via = gf.get_component(via_stack, size=via_stack_size)
    else:
        via = gf.get_component(via_stack)
    c1 = c << via
    c2 = c << via
    c1.xmax = -length_x / 2 + cb.x - via_stack_offset[0]
    c2.xmin = length_x / 2 + cb.x + via_stack_offset[0]
    c1.movey(via_stack_offset[1])
    c2.movey(via_stack_offset[1])
    p1 = c1.ports.filter(orientation=port_orientation)
    p2 = c2.ports.filter(orientation=port_orientation)
    if not p1:
        valid_orientations = {port.orientation for port in via.ports}
        raise ValueError(
            f"No ports found for port_orientation {port_orientation} in {valid_orientations}"
        )
    c.add_ports(p1, prefix="l_")
    c.add_ports(p2, prefix="r_")
    for prefix in ("l_", "r_"):
        c.add_pin(
            prefix[0],
            [
                port_name
                for port_name in c.ports.names()
                if port_name.startswith(prefix)
            ],
        )
    # gdsfactory flattens here, so the netlist records no instances.
    c.flatten()
    return c


def ring_double_heater(
    gap: float = 0.2,
    gap_top: float | None = None,
    gap_bot: float | None = None,
    radius: float | None = 10.0,
    length_x: float = 1.0,
    length_y: float = 0.01,
    coupler_ring: gt.ComponentSpecOrComponent = "coupler_ring",
    coupler_ring_top: gt.ComponentSpecOrComponent | None = None,
    straight: gt.ComponentSpecOrComponent = "straight",
    bend: gt.ComponentSpecOrComponent = "bend_euler",
    cross_section_heater: gf.cross_section.CrossSectionSpec = "heater_metal",
    cross_section_waveguide_heater: gf.cross_section.CrossSectionSpec = "strip_heater_metal",
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
    via_stack: gt.ComponentSpecOrComponent = "via_stack_heater_mtop_mini",
    port_orientation: float | None = None,
    via_stack_offset: tuple[float, float] = (1, 0),
    via_stack_size: tuple[float, float] | None = None,
    with_drop: bool = True,
    length_extension: float | None = None,
    length_extension_top: float | None = None,
    length_extension_bot: float | None = None,
) -> gf.Component:
    """Returns a double bus ring with heater on top.

    two couplers (ct: top, cb: bottom)
    connected with two vertical straights (sl: left, sr: right)

    Args:
        gap: gap between for coupler.
        gap_top: gap for the top coupler. Defaults to gap.
        gap_bot: gap for the bottom coupler. Defaults to gap.
        radius: for the bend and coupler.
        length_x: ring coupler length.
        length_y: vertical straight length.
        coupler_ring: ring coupler spec.
        coupler_ring_top: ring coupler spec for coupler away from vias (defaults to coupler_ring)
        straight: straight spec.
        bend: bend spec.
        cross_section_heater: for heater.
        cross_section_waveguide_heater: for waveguide with heater.
        cross_section: for regular waveguide.
        via_stack: for heater to routing metal.
        port_orientation: for electrical ports to promote from via_stack.
        via_stack_offset: x,y offset for via_stack.
        via_stack_size: size of via_stack.
        with_drop: adds drop ports.
        length_extension: straight length extension at the end of the coupler bottom ports.
        length_extension_top: straight length extension at the end of the coupler top ports.
        length_extension_bot: straight length extension at the end of the coupler bottom ports.

    ```text
           o2──────▲─────────o3
                   │gap_top
           xx──────▼─────────xxx
          xxx                   xxx
        xxx                       xxx
       xx                           xxx
       x                             xxx
      xx                              xx▲
      xx                              xx│length_y
      xx                              xx▼
      xx                             xx
       xx          length_x          x
        xx     ◄───────────────►    x
         xx                       xxx
           xx                   xxx
            xxx──────▲─────────xxx
                     │gap
             o1──────▼─────────o4
    ```

    Notes:
        An add-drop ring whose bends carry a heater: two `coupler_ring`s whose
        bends are `cross_section_waveguide_heater`, joined by heater risers and
        bridged by a `cross_section_heater` top, with a `via_stack` on each side.
        `o1`/`o2` are the lower bus, `o3`/`o4` the upper; `l_e*`/`r_e*` are the via
        stacks' ports (`port_orientation` selects which to promote).
    """
    cross_section_heater = gf.get_cross_section(cross_section_heater)
    cross_section_waveguide_heater = gf.get_cross_section(
        cross_section_waveguide_heater
    )
    cross_section = gf.get_cross_section(cross_section)
    return _ring_double_heater(
        "ring_double_heater",
        gap=gap,
        gap_top=gap_top,
        gap_bot=gap_bot,
        radius=radius,
        length_x=length_x,
        length_y=length_y,
        coupler_ring=coupler_ring,
        coupler_ring_top=coupler_ring_top,
        straight=straight,
        bend=bend,
        cross_section_heater=cross_section_heater,
        cross_section_waveguide_heater=cross_section_waveguide_heater,
        cross_section=cross_section,
        via_stack=via_stack,
        port_orientation=port_orientation,
        via_stack_offset=via_stack_offset,
        via_stack_size=via_stack_size,
        with_drop=with_drop,
        length_extension=length_extension,
        length_extension_top=length_extension_top,
        length_extension_bot=length_extension_bot,
    )


def ring_single_heater(
    gap: float = 0.2,
    gap_top: float = 0.0,
    gap_bot: float = 0.0,
    radius: float = 10.0,
    length_x: float = 1.0,
    length_y: float = 0.01,
    length_extension: float = 0.0,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
) -> gf.Component:
    """`ring_double_heater` without the drop: the top coupler is replaced by two
    heater bends and a straight, so the ring is an all-pass one. Ports `o1`/`o2`
    are the bus, `l_e*`/`r_e*` the via stacks'.

    Args:
        gap: gap between for coupler.
        gap_top: gap for the top coupler. Defaults to gap.
        gap_bot: gap for the bottom coupler. Defaults to gap.
        radius: for the bend and coupler.
        length_x: ring coupler length.
        length_y: vertical straight length.
        length_extension: straight length extension at the end of the coupler bottom ports.
        cross_section: for regular waveguide.

    ```text
           o2──────▲─────────o3
                   │gap_top
           xx──────▼─────────xxx
          xxx                   xxx
        xxx                       xxx
       xx                           xxx
       x                             xxx
      xx                              xx▲
      xx                              xx│length_y
      xx                              xx▼
      xx                             xx
       xx          length_x          x
        xx     ◄───────────────►    x
         xx                       xxx
           xx                   xxx
            xxx──────▲─────────xxx
                     │gap
             o1──────▼─────────o4
    ```
    """
    cross_section = gf.get_cross_section(cross_section)
    return _ring_double_heater(
        "ring_single_heater",
        gap=gap,
        gap_top=gap_top,
        gap_bot=gap_bot,
        radius=radius,
        length_x=length_x,
        length_y=length_y,
        coupler_ring="coupler_ring",
        coupler_ring_top=None,
        straight="straight",
        bend="bend_euler",
        cross_section_heater=heater_metal(),
        cross_section_waveguide_heater=strip_heater_metal(),
        cross_section=cross_section,
        via_stack="via_stack_heater_mtop_mini",
        port_orientation=None,
        via_stack_offset=(1, 0),
        via_stack_size=None,
        with_drop=False,
        length_extension=length_extension,
        length_extension_top=None,
        length_extension_bot=None,
    )
