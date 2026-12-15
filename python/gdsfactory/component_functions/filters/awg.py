"""filters.awg: gdsfactory-compatible cells rebuilt with gdsfactory10."""

from typing import Any

import numpy as np

import gdsfactory as gf
import gdsfactory.typings as gt
from gdsfactory import routing
from gdsfactory.component_functions.tapers._helpers import core, profile

__all__ = [
    "awg",
    "free_propagation_region",
    "free_propagation_region_input",
    "free_propagation_region_output",
]


def _free_propagation_region(
    name: str,
    width1: float,
    width2: float,
    length: float,
    wg_width: float,
    inputs: Any,
    outputs: Any,
    cross_section: gf.cross_section.CrossSectionSpec,
) -> gf.Component:
    layer, _ = core(cross_section)
    c = gf.Component(name)
    c.add_polygon(
        [
            (0, width1 / 2),
            (length, width2 / 2),
            (length, -width2 / 2),
            (0, -width1 / 2),
        ],
        layer,
    )
    port = profile(cross_section, wg_width)
    if inputs == 1:
        c.add_port("o1", 0, 0, 180, port)
    else:
        for i, y in enumerate(
            np.linspace(-width1 / 2 + wg_width / 2, width1 / 2 - wg_width / 2, inputs)
        ):
            c.add_port(f"W{i}", 0, gf.snap.snap_to_grid(float(y)), 180, port)
    for i, y in enumerate(
        np.linspace(-width2 / 2 + wg_width / 2, width2 / 2 - wg_width / 2, outputs)
    ):
        c.add_port(f"E{i}", length, gf.snap.snap_to_grid(float(y)), 0, port)
    return c


def free_propagation_region(
    width1: float = 2.0,
    width2: float = 20.0,
    length: float = 20.0,
    wg_width: float = 0.5,
    inputs: int = 1,
    outputs: int = 10,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
) -> gf.Component:
    r"""Free propagation region.

    Args:
        width1: width of the input region.
        width2: width of the output region.
        length: length of the free propagation region.
        wg_width: waveguide width.
        inputs: number of inputs.
        outputs: number of outputs.
        cross_section: cross_section function.

                 length
                 <-->
                   /|
                  / |
           width1|  | width2
                  \ |
                   \|

    Notes:
        A slab widening from `width1` to `width2` over `length`, as in an AWG:
        `inputs` ports `W<i>` (one: `o1`) on its narrow side and `outputs`
        ports `E<i>` spread over its wide side.
    """
    cross_section = gf.get_cross_section(cross_section)
    return _free_propagation_region(
        "free_propagation_region",
        width1,
        width2,
        length,
        wg_width,
        inputs,
        outputs,
        cross_section,
    )


def free_propagation_region_input(
    width1: float = 2.0,
    width2: float = 20.0,
    length: float = 20.0,
    wg_width: float = 0.5,
    inputs: int = 1,
    outputs: int = 10,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
) -> gf.Component:
    r"""A `free_propagation_region` with one input.

    Args:
        width1: width of the input region.
        width2: width of the output region.
        length: length of the free propagation region.
        wg_width: waveguide width.
        inputs: number of inputs.
        outputs: number of outputs.
        cross_section: cross_section function.

                 length
                 <-->
                   /|
                  / |
           width1|  | width2
                  \ |
                   \|
    """
    cross_section = gf.get_cross_section(cross_section)
    return _free_propagation_region(
        "free_propagation_region_input",
        width1,
        width2,
        length,
        wg_width,
        inputs,
        outputs,
        cross_section,
    )


def free_propagation_region_output(
    width1: float = 10.0,
    width2: float = 20.0,
    length: float = 20.0,
    wg_width: float = 0.5,
    inputs: int = 10,
    outputs: int = 10,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
) -> gf.Component:
    r"""A `free_propagation_region` with ten inputs over a 10 um side.

    Args:
        width1: width of the input region.
        width2: width of the output region.
        length: length of the free propagation region.
        wg_width: waveguide width.
        inputs: number of inputs.
        outputs: number of outputs.
        cross_section: cross_section function.

                 length
                 <-->
                   /|
                  / |
           width1|  | width2
                  \ |
                   \|
    """
    cross_section = gf.get_cross_section(cross_section)
    return _free_propagation_region(
        "free_propagation_region_output",
        width1,
        width2,
        length,
        wg_width,
        inputs,
        outputs,
        cross_section,
    )


def awg(
    arms: int = 10,
    outputs: int = 3,
    free_propagation_region_input_function: gt.ComponentSpecOrComponent = "free_propagation_region_input",
    free_propagation_region_output_function: gt.ComponentSpecOrComponent = "free_propagation_region_output",
    fpr_spacing: float = 50.0,
    arm_spacing: float = 1.0,
    length_increment: float = 0.0,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
) -> gf.Component:
    """Returns an Arrayed Waveguide grating.

    To simulate you can use
    <https://github.com/dnrobin/awg-python>

    Args:
        arms: number of arms.
        outputs: number of outputs.
        free_propagation_region_input_function: for input.
        free_propagation_region_output_function: for output.
        fpr_spacing: x separation between input/output free propagation region.
        arm_spacing: y separation between arms (used when length_increment == 0).
        length_increment: constant length step dL (um); when > 0 the arms form a nested fan where arm i is exactly i*dL longer than arm 0 -- the property that makes an AWG disperse light by wavelength.
        cross_section: cross_section function.

    Notes:
        An arrayed waveguide grating: two free-propagation regions, their arms
        joined by a `route_bundle`, as gdsfactory9's `awg` with `length_increment=0`.
    """
    c = gf.Component("awg")
    fpr_in = gf.get_component(
        free_propagation_region_input_function,
        inputs=1,
        outputs=arms,
        cross_section=cross_section,
    )
    fpr_out = gf.get_component(
        free_propagation_region_output_function,
        inputs=outputs,
        outputs=arms,
        cross_section=cross_section,
    )
    fpr_in_ref = c << fpr_in
    fpr_out_ref = c << fpr_out

    if length_increment > 0:
        # gdsfactory's `length_increment` path: the output
        # region is mirrored in x and set one `fpr_spacing` away, and arm `i`
        # climbs `i * length_increment / 2` and comes back down, so it is
        # exactly `i * length_increment` longer than the first.
        fpr_out_ref.mirror_x()
        e0 = fpr_in_ref.ports["E0"]
        fpr_out_ref.movex(e0.x + fpr_spacing - fpr_out_ref.ports["E0"].x)
        fpr_out_ref.movey(e0.y - fpr_out_ref.ports["E0"].y)
        gap = fpr_out_ref.ports["E0"].x - e0.x
        profile = gf.get_cross_section(cross_section)
        bend_radius = getattr(profile, "radius", None) or 10.0
        margin = max(4.0, bend_radius) + 1.0
        # gdsfactory staggers the arms' rise to keep them apart; gdsfactory10's router
        # takes them at a **uniform** one, which is a routing re-model — the
        # arm lengths, which is what `length_increment` *is*, are unaffected.
        stagger = 0.0
        lengths = []
        for corner in range(arms):
            p_in = fpr_in_ref.ports[f"E{corner}"]
            p_out = fpr_out_ref.ports[f"E{corner}"]
            rise_x = margin + (arms - 1 - corner) * stagger
            climb = corner * length_increment / 2.0
            # The arm climbs `h` after its first straight and comes back down
            # before its last, so the two verticals add exactly `2h`. Every leg
            # is axis-aligned, as a manhattan route needs.
            level = p_out.y + climb
            waypoints = [
                (p_in.x, p_in.y),
                (p_in.x + rise_x, p_in.y),
                (p_in.x + rise_x, level),
                (p_out.x - rise_x, level),
                (p_out.x - rise_x, p_out.y),
                (p_out.x, p_out.y),
            ]
            # A corner that does not turn is not a corner: keep only the points
            # the polyline actually turns at, or a straight arm reads as a
            # degenerate bend.
            waypoints = [
                point
                for index, point in enumerate(waypoints)
                if index in (0, len(waypoints) - 1)
                or (
                    (
                        point[0] - waypoints[index - 1][0],
                        point[1] - waypoints[index - 1][1],
                    )
                    != (
                        waypoints[index + 1][0] - point[0],
                        waypoints[index + 1][1] - point[1],
                    )
                )
            ]
            routing.route_single(
                c, p_in, p_out, cross_section=cross_section, waypoints=waypoints
            )
            # The **backbone** gdsfactory records: the plan's own length, where
            # the horizontal legs span `gap` and the climb adds `2h` — arm `i` is
            # then exactly `i * length_increment` longer than the first, measured
            # in microns.
            lengths.append(gap + 2.0 * climb)
        c.info["arm_lengths"] = [round(length, 4) for length in lengths]
        c.add_port("o1", port=fpr_in_ref.ports["o1"])
        for index, port in enumerate(
            port for port in fpr_out_ref.ports if port.name.startswith("W")
        ):
            c.add_port(f"E{index}", port=port)
        return c

    fpr_in_ref.rotate(90)
    fpr_out_ref.rotate(90)
    fpr_out_ref.x += fpr_spacing

    routing.route_bundle(
        c,
        [port for port in fpr_out_ref.ports if port.name.startswith("E")],
        [port for port in fpr_in_ref.ports if port.name.startswith("E")],
        sort_ports=True,
        separation=arm_spacing,
        cross_section=cross_section,
    )

    c.add_port("o1", port=fpr_in_ref.ports["o1"])
    for index, port in enumerate(
        port for port in fpr_out_ref.ports if port.name.startswith("W")
    ):
        c.add_port(f"E{index}", port=port)
    return c
