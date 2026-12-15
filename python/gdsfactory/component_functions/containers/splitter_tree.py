"""containers.splitter_tree: gdsfactory-compatible cells rebuilt with gdsfactory10."""

from typing import Any

import gdsfactory as gf
import gdsfactory.typings as gt
from gdsfactory import routing
from gdsfactory.component_functions.containers._helpers import _as_component

__all__ = ["splitter_tree", "switch_tree"]


def splitter_tree(
    coupler: gt.ComponentSpecOrComponent = "mmi1x2",
    noutputs: int = 4,
    spacing: tuple[float, float] = (90.0, 50.0),
    bend_s: gt.ComponentSpecOrComponent = "bend_s",
    bend_s_xsize: float | None = 0.0,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
) -> gf.Component:
    """Tree of power splitters.

    Args:
        coupler: coupler factory.
        noutputs: number of outputs.
        spacing: x, y spacing between couplers.
        bend_s: Sbend function for termination.
        bend_s_xsize: xsize for the sbend.
        cross_section: cross_section.

             __|
          __|  |__
        _|  |__
         |__        dy

          dx

    Notes:
        A binary tree of `coupler`s, `noutputs` wide, each pair in a column
        joined from the one before by a `route_bundle`; the last column ends in
        `bend_s` S-bends.
    """

    cross_section = gf.get_cross_section(cross_section)
    coupler = gf.get_component(coupler)

    import numpy as np

    c = gf.Component("splitter_tree")
    dx, dy = spacing

    coupler = _as_component(coupler)

    def by_orientation(orientation: float) -> Any:
        key = {
            0: lambda port: -port.y,
            180: lambda port: port.y,
            90: lambda port: port.x,
            270: lambda port: -port.x,
        }[orientation]
        waveguide_layer = gf.get_layer("WG")[0]
        optical = (
            port
            for port in coupler.ports
            if not port.cross_section_name.startswith("gdsf.builtin.")
            or f"layer={waveguide_layer}," in port.cross_section_name
        )
        return sorted(
            (port for port in optical if round(port.angle) % 360 == orientation),
            key=key,
        )

    west = by_orientation(180)
    east = by_orientation(0)
    e1_port_name = east[0].name
    e0_port_name = east[1].name
    w0_port_name = west[0].name

    bend = None
    if bend_s:
        dy_coupler_ports = abs(
            coupler.ports[e0_port_name].center[1]
            - coupler.ports[e1_port_name].center[1]
        )
        bend_s_ysize = dy / 4 - dy_coupler_ports / 2
        bend_s_xsize = bend_s_xsize or dx
        bend = gf.get_component(
            bend_s,
            cross_section=cross_section,
            size=(bend_s_xsize, bend_s_ysize),
        )

    cols = int(np.log2(noutputs))
    i = 0

    for col in range(cols):
        ncouplers = int(2**col)
        y0 = -0.5 * dy * 2 ** (cols - 1)
        for row in range(ncouplers):
            x = col * dx
            y = y0 + (row + 0.5) * dy * 2 ** (cols - col - 1)
            ref = c.add_ref(coupler, name=f"coupler_{col}_{row}")
            ref.move((x, y))
            if col == 0:
                for port in ref.ports:
                    if port.name not in [e0_port_name, e1_port_name]:
                        c.add_port(f"{port.name}_{col}_{i}", port=port)
                        i += 1
            if col > 0:
                port_name = e0_port_name if row % 2 == 0 else e1_port_name
                routing.route_bundle(
                    c,
                    c.insts[f"coupler_{col - 1}_{row // 2}"].ports[port_name],
                    ref["o1"],
                    cross_section=cross_section,
                )
            if cols > col > 0:
                for port in ref.ports:
                    if port.name not in [
                        "o1",
                        e0_port_name,
                        e1_port_name,
                        w0_port_name,
                    ]:
                        c.add_port(f"{port.name}_{col}_{i}", port=port)
                        i += 1
            if col == cols - 1 and bend is None:
                for port in ref.ports:
                    if port.name in [e1_port_name, e0_port_name]:
                        c.add_port(f"{port.name}_{col}_{i}", port=port)
                        i += 1
            if col == cols - 1 and bend is not None:
                btop = c << bend
                bbot = c << bend
                bbot.mirror_x(0.0)
                btop.connect("o1", ref[e1_port_name])
                bbot.connect("o1", ref[e0_port_name])
                c.add_port(f"{btop.ports['o2'].name}_{col}_{i}", port=btop.ports["o2"])
                i += 1
                c.add_port(f"{bbot.ports['o2'].name}_{col}_{i}", port=bbot.ports["o2"])
                i += 1

    return c


def switch_tree(
    *,
    mzi1x2_2x2_heater: gt.ComponentSpecOrComponent,
    splitter_tree: gt.ComponentSpecOrComponent,
) -> gf.Component:
    """gdsfactory9's `switch_tree`: a `splitter_tree` of `mzi1x2_2x2_heater`s at
    a 500/100 spacing.

    Args:

             __|
          __|  |__
        _|  |__
         |__        dy

          dx
    """
    return gf.get_cell(splitter_tree)(
        coupler=gf.get_cell(mzi1x2_2x2_heater)(), spacing=(500.0, 100.0)
    )
