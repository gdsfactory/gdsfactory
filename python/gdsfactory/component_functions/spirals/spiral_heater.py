"""spirals.spiral_heater: gdsfactory-compatible cells rebuilt with gdsfactory10."""

from collections.abc import Sequence

import numpy as np

import gdsfactory as gf
import gdsfactory.typings as gt
from gdsfactory.component_functions import _geometry as geometry
from gdsfactory.component_functions import _numerics

__all__ = [
    "spiral_racetrack",
    "spiral_racetrack_fixed_length",
    "spiral_racetrack_heater_doped",
    "spiral_racetrack_heater_metal",
]


def _racetrack_component(
    straight_length: float,
    min_radius: float | None,
    spacings: Sequence[float],
    straight: gt.ComponentSpecOrComponent,
    bend: gt.ComponentSpecOrComponent,
    bend_s: gt.ComponentSpecOrComponent,
    cross_section: gf.cross_section.CrossSectionSpec,
    cross_section_s: gf.cross_section.CrossSectionSpec | None,
    extra_90_deg_bend: bool,
    allow_min_radius_violation: bool,
    *,
    bends: Sequence[gf.Component] | None = None,
    extra_bend: gf.Component | None = None,
) -> gf.Component:
    """Build the racetrack geometry, optionally reusing prebuilt bends."""
    cross_section = gf.get_cross_section(cross_section)
    c = gf.Component("spiral_racetrack")
    _bend_s = gf.get_component(
        bend_s,
        size=(straight_length, -min_radius * 2 + spacings[0]),
        cross_section=cross_section_s or cross_section,
        allow_min_radius_violation=allow_min_radius_violation,
    )
    bend_s_ref = c << _bend_s
    c.info["length"] = _bend_s.info["length"]
    if bends is None:
        bends = [
            gf.get_component(
                bend,
                angle=180.0,
                radius=min_radius + sum(spacings[:i]),
                cross_section=cross_section,
                allow_min_radius_violation=allow_min_radius_violation,
            )
            for i in range(len(spacings))
        ]
    _straight = gf.get_component(
        straight, length=straight_length, cross_section=cross_section
    )
    ports = []
    for port in bend_s_ref.ports:
        for _bend in bends:
            bend_ref = (c << _bend).connect("o1", port)
            straight_ref = (c << _straight).connect("o1", bend_ref["o2"])
            port = straight_ref["o2"]
            c.info["length"] += _bend.info["length"] + _straight.info["length"]
        ports.append(port)
    c.add_port("o1", port=ports[0])
    if extra_90_deg_bend:
        if extra_bend is None:
            extra_bend = gf.get_component(
                bend,
                angle=90.0,
                radius=min_radius + sum(spacings),
                cross_section=cross_section,
                allow_min_radius_violation=allow_min_radius_violation,
            )
        bend_ref = c << extra_bend
        bend_ref.connect("o1", ports[1])
        c.info["length"] += extra_bend.info["length"]
        c.add_port("o2", port=bend_ref["o2"])
    else:
        c.add_port("o2", port=ports[1])
    return c


def spiral_racetrack(
    straight_length: float = 20.0,
    min_radius: float | None = 10.0,
    spacings: Sequence[float] = (2, 2, 3, 3, 2, 2),
    straight: gt.ComponentSpecOrComponent = "straight",
    bend: gt.ComponentSpecOrComponent = "bend_euler",
    bend_s: gt.ComponentSpecOrComponent = "bend_s",
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
    cross_section_s: gf.cross_section.CrossSectionSpec | None = None,
    extra_90_deg_bend: bool = False,
    allow_min_radius_violation: bool = False,
) -> gf.Component:
    """Returns Racetrack-Spiral.

    Args:
        straight_length: length of the straight segments in um.
        min_radius: smallest radius in um.
        spacings: space between the center of neighboring waveguides in um.
        straight: factory to generate the straight segments.
        bend: factory to generate the bend segments.
        bend_s: factory to generate the s-bend segments.
        cross_section: cross-section of the waveguides.
        cross_section_s: cross-section of the s bend waveguide (optional).
        extra_90_deg_bend: if True, we add an additional straight + 90 degree bent at the output, so the output port is looking down.
        allow_min_radius_violation: if True, will allow the s-bend to have a smaller radius than the minimum radius.

    Notes:
        A racetrack spiral: from each end of a `bend_s`, a series of 180-degree
        bends and `straight`s, one per spacing. `extra_90_deg_bend` adds a 90-degree
        bend at the second output so it faces down.
    """
    return _racetrack_component(
        straight_length,
        min_radius,
        spacings,
        straight,
        bend,
        bend_s,
        cross_section,
        cross_section_s,
        extra_90_deg_bend,
        allow_min_radius_violation,
    )


def _electrical_straight(
    length: float = 10.0, cross_section: gf.cross_section.CrossSectionSpec = "npp"
) -> gf.Component:
    """A straight on an electrical profile, ports `e1` (west) and `e2` -- what
    gdsfactory9's `straight` names its ports on a non-optical cross-section."""
    cross_section = gf.get_cross_section(cross_section)
    c = gf.Component("_electrical_straight")
    geometry.sweep(
        c, [(0.0, 0.0), (length, 0.0)], cross_section, 0, 0, ports=("e1", "e2")
    )
    return c


def spiral_racetrack_heater_metal(
    min_radius: float | None = 10.0,
    straight_length: float = 30.0,
    spacing: float = 2.0,
    num: int = 8,
    straight: gt.ComponentSpecOrComponent = "straight",
    bend: gt.ComponentSpecOrComponent = "bend_euler",
    bend_s: gt.ComponentSpecOrComponent = "bend_s",
    waveguide_cross_section: gf.cross_section.CrossSectionSpec = "strip",
    heater_cross_section: gf.cross_section.CrossSectionSpec = "heater_metal",
    via_stack: gt.ComponentSpecOrComponent = "via_stack_heater_mtop",
    *,
    _electrical_straight: gt.ComponentSpecOrComponent,
    bend_euler: gt.ComponentSpecOrComponent,
    spiral_racetrack: gt.ComponentSpecOrComponent,
) -> gf.Component:
    """Returns spiral racetrack with a heater above.

    based on <https://doi.org/10.1364/OL.400230> .

    Args:
        min_radius: smallest radius. Defaults to the radius of the cross-section.
        straight_length: length of the straight segments.
        spacing: space between the center of neighboring waveguides.
        num: number of loops.
        straight: factory to generate the straight segments.
        bend: factory to generate the bend segments.
        bend_s: factory to generate the s-bend segments.
        waveguide_cross_section: cross-section of the waveguides.
        heater_cross_section: cross-section of the heater.
        via_stack: via stack to connect the heater to the metal layer.

    Notes:
        A racetrack spiral with a metal heater above it (gdsfactory9's
        `spiral_racetrack_heater_metal`): a 180-degree `bend_euler` on the
        `heater_cross_section` profile joined to a heater straight at each spiral port,
        with a via stack at each heater end (`top_`/`bot_` ports).

        `waveguide_cross_section`, `heater_cross_section` and `via_stack` are the
        process the cell is drawn in: a called-out PDK hands its own, so the internal
        spiral and heater stack are drawn on that PDK's layers rather than the library's.
    """
    waveguide_cross_section = gf.get_cross_section(waveguide_cross_section)
    heater_cross_section = gf.get_cross_section(heater_cross_section)
    if min_radius is None:
        min_radius = waveguide_cross_section.radius_min
    c = gf.Component("spiral_racetrack_heater_metal")
    spiral = c << gf.get_cell(spiral_racetrack)(
        straight_length=straight_length,
        min_radius=min_radius,
        spacings=(spacing,) * num,
        straight=straight,
        bend=bend,
        bend_s=bend_s,
        cross_section=waveguide_cross_section,
    )
    heater_straight = gf.get_cell(_electrical_straight)(
        straight_length, heater_cross_section
    )
    heater_top = c << heater_straight
    heater_bot = c << heater_straight
    heater_bend = c << gf.get_cell(bend_euler)(
        angle=180.0,
        radius=min_radius + spacing * (num // 2 + 1),
        cross_section=heater_cross_section,
    )
    heater_bend.y = spiral.y
    heater_bend.x = spiral.x + min_radius + spacing * (num // 2 + 1)
    heater_top.connect(
        "e1",
        heater_bend["o1"],
        allow_width_mismatch=True,
        allow_layer_mismatch=True,
        allow_type_mismatch=True,
    )
    heater_bot.connect(
        "e1",
        heater_bend["o2"],
        allow_width_mismatch=True,
        allow_layer_mismatch=True,
        allow_type_mismatch=True,
    )
    c.add_ports(spiral.ports)
    via = gf.get_component(via_stack)
    via_stack_top = c << via
    via_stack_bot = c << via
    via_stack_top.connect(
        "e3",
        heater_bot["e2"],
        allow_layer_mismatch=True,
        allow_width_mismatch=True,
        allow_type_mismatch=True,
    )
    via_stack_bot.connect(
        "e3",
        heater_top["e2"],
        allow_layer_mismatch=True,
        allow_width_mismatch=True,
        allow_type_mismatch=True,
    )
    c.add_ports(via_stack_top.ports, prefix="top_")
    c.add_ports(via_stack_bot.ports, prefix="bot_")
    for prefix in ("top_", "bot_"):
        c.add_pin(
            prefix[:-1], [name for name in c.ports.names() if name.startswith(prefix)]
        )
    return c


def spiral_racetrack_heater_doped(
    min_radius: float | None = 10.0,
    straight_length: float = 30.0,
    spacing: float = 2.0,
    num: int = 8,
    straight: gt.ComponentSpecOrComponent = "straight",
    bend: gt.ComponentSpecOrComponent = "bend_euler",
    bend_s: gt.ComponentSpecOrComponent = "bend_s",
    waveguide_cross_section: gf.cross_section.CrossSectionSpec = "strip",
    heater_cross_section: gf.cross_section.CrossSectionSpec = "npp",
    *,
    _electrical_straight: gt.ComponentSpecOrComponent,
    spiral_racetrack: gt.ComponentSpecOrComponent,
) -> gf.Component:
    """Returns spiral racetrack with a heater between the loops.

    based on <https://doi.org/10.1364/OL.400230> but with the heater between the loops.

    Args:
        min_radius: smallest radius in um. Defaults to the radius of the cross-section.
        straight_length: length of the straight segments in um.
        spacing: space between the center of neighboring waveguides in um.
        num: number.
        straight: factory to generate the straight segments.
        bend: factory to generate the bend segments.
        bend_s: factory to generate the s-bend segments.
        waveguide_cross_section: cross-section of the waveguides.
        heater_cross_section: cross-section of the heater.

    Notes:
        A racetrack spiral with a doped heater between its loops (gdsfactory9's
        `spiral_racetrack_heater_doped`): an `npp` straight joined to each spiral
        port, flipped 180 degrees about it (kfactory's `copy_polar`) and shifted
        half the spiral width, re-exported as `top_`/`bot_` ports.

        `straight`/`bend`/`bend_s` and `waveguide_cross_section` are the spiral's
        factories and profile; `heater_cross_section` is the heater's, as
        gdsfactory9's.
    """
    c = gf.Component("spiral_racetrack_heater_doped")
    spacings = (
        (spacing,) * (num // 2) + (spacing + 1,) * 2 + (spacing,) * (num // 2 - 2)
    )
    waveguide_cross_section = gf.get_cross_section(waveguide_cross_section)
    spiral = c << gf.get_cell(spiral_racetrack)(
        straight_length=straight_length,
        min_radius=min_radius,
        spacings=spacings,
        straight=straight,
        bend=bend,
        bend_s=bend_s,
        cross_section=waveguide_cross_section,
    )
    heater_cross_section = gf.get_cross_section(heater_cross_section)
    heater_straight = gf.get_cell(_electrical_straight)(
        straight_length, heater_cross_section
    )
    heater_top = c << heater_straight
    heater_bot = c << heater_straight
    for ref, target, dy in (
        (heater_bot, spiral["o1"], -spacing * (num // 2 - 1)),
        (heater_top, spiral["o2"], spacing * (num // 2 - 1)),
    ):
        ref.rotate((target.angle - ref["e1"].angle) % 360)
        ref.move(ref["e1"].center, target.center)
        ref.movey(dy)
    c.add_ports(spiral.ports)
    c.add_ports(heater_top.ports, prefix="top_")
    c.add_ports(heater_bot.ports, prefix="bot_")
    for prefix in ("top_", "bot_"):
        c.add_pin(
            prefix[:-1], [name for name in c.ports.names() if name.startswith(prefix)]
        )
    return c


def _get_min_sbend_size(
    size: tuple[float | None, float | None],
    cross_section: gf.cross_section.CrossSectionSpec,
    num_points: int = 100,
) -> float:
    """Smallest sampled size meeting the profile radius, or infinity if none do."""
    x, y = size
    if x is None and y is not None:
        known = y
    elif y is None and x is not None:
        known = x
    else:
        raise ValueError("one of the two elements in size has to be None")
    min_radius = gf.get_cross_section(cross_section).radius_min
    max_size = float(np.sqrt(np.abs(min_radius * known)) * 2.5)
    if max_size == 0:
        return float("inf")
    t = np.linspace(0, 1, 201)
    dt = _numerics._centered_diff(t)
    _, w1, w2, w3 = geometry._bezier_weights_array(3, len(t)).T
    min_size = float("inf")
    for candidate in np.linspace(max_size, 0.1 * max_size, num_points):
        dx, dy = (candidate, known) if x is None else (known, candidate)
        points = np.empty((len(t), 2))
        points[:, 0] = w1 * (dx / 2) + w2 * (dx / 2) + w3 * dx
        points[:, 1] = w2 * dy + w3 * dy
        if 1 / max(np.abs(_numerics.curvature(points, t, dt=dt))) >= min_radius:
            min_size = float(candidate)
        elif x is None:
            # Shortening the run tightens the bend. Reducing the offset
            # instead can bring an initially too-tight bend back into range.
            break
    return min_size


def _req_straight_len(
    length: float = 1000.0,
    in_out_port_spacing: float = 100.0,
    min_radius: float | None = 10.0,
    spacings: Sequence[float] = (1.0, 1.0),
    bend: gt.ComponentSpecOrComponent = "bend_euler",
    bend_s: gt.ComponentSpecOrComponent = "bend_s",
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
    cross_section_s_bend: gf.cross_section.CrossSectionSpec | None = None,
    *,
    spiral_racetrack: gt.ComponentSpecOrComponent,
    straight: gt.ComponentSpecOrComponent = "straight",
) -> float:
    """The straight length whose `spiral_racetrack` has the target total length."""
    cross_section = gf.get_cross_section(cross_section)
    cross_section_s_bend = cross_section_s_bend or cross_section
    min_straight = _get_min_sbend_size(
        (None, -min_radius * 2 + spacings[0]), cross_section_s_bend
    )
    if not np.isfinite(min_straight):
        raise ValueError(
            "the inner S-bend is too tight; increase the in-out port spacing"
        )

    _bend = gf.get_component(
        bend, angle=90.0, radius=min_radius, cross_section=cross_section_s_bend
    )
    ports = list(_bend.ports)
    tx = abs(ports[0].x - ports[1].x)
    ty = abs(ports[0].y - ports[1].y)
    bend_length = _bend.info["length"]
    spiral_cell = gf.get_cell(spiral_racetrack)
    # The built-in spiral can be measured from its geometry directly, without
    # staging a throwaway artifact per trial length or rebuilding its bends.
    builtin = (
        getattr(spiral_cell, "cell_name", None)
        == "gdsfactory.components.spirals.spiral_heater.spiral_racetrack"
    )
    bends: Sequence[gf.Component] | None = None
    extra_bend: gf.Component | None = None
    if builtin:
        bends = [
            gf.get_component(
                bend,
                angle=180.0,
                radius=min_radius + sum(spacings[:i]),
                cross_section=cross_section,
                allow_min_radius_violation=False,
            )
            for i in range(len(spacings))
        ]
        extra_bend = gf.get_component(
            bend,
            angle=90.0,
            radius=min_radius + sum(spacings),
            cross_section=cross_section,
            allow_min_radius_violation=False,
        )

    def _measure(straight_length: float) -> tuple[float, float, float]:
        if builtin:
            _spiral = _racetrack_component(
                straight_length=straight_length,
                min_radius=min_radius,
                spacings=spacings,
                straight=straight,
                bend=bend,
                bend_s=bend_s,
                cross_section=cross_section,
                cross_section_s=cross_section_s_bend,
                extra_90_deg_bend=True,
                allow_min_radius_violation=False,
                bends=bends,
                extra_bend=extra_bend,
            )
        else:
            _spiral = spiral_cell(
                min_radius=min_radius,
                straight_length=straight_length,
                spacings=spacings,
                straight=straight,
                bend=bend,
                bend_s=bend_s,
                cross_section=cross_section,
                cross_section_s=cross_section_s_bend,
                extra_90_deg_bend=True,
            )
        o1 = _spiral.ports["o1"]
        o2 = _spiral.ports["o2"]
        if o1.x > o2.x:
            o1_x, o2_x, xmin = -o1.x, -o2.x, -_spiral.xmax
        else:
            o1_x, o2_x, xmin = o1.x, o2.x, _spiral.xmin
        rem_x = (o1_x + in_out_port_spacing - o2_x) - tx
        rem_y = abs(o1.y - o2.y) - ty
        total = _spiral.info["length"] + (o1_x - xmin) + rem_x + rem_y + bend_length
        return float(total), float(o2_x - o1_x), float(rem_y)

    min_length, o2_span_min, rem_y = _measure(min_straight)
    # `o2_x - o1_x` grows 1:1 with `straight_length`; cap `straight_length` so
    # the output route retains horizontal clearance `tx` for its 90-degree bend
    # without looping back into the spiral.
    o2_offset = o2_span_min - min_straight
    max_straight = in_out_port_spacing - o2_offset - tx
    if max_straight < min_straight:
        needed = min_straight + o2_offset + tx
        raise ValueError(
            f"in_out_port_spacing={in_out_port_spacing} um is too small for the spiral "
            f"and output bend (need at least {needed:.2f} um); increase "
            f"in_out_port_spacing or reduce n_straight_sections"
        )
    if rem_y < -1e-9:
        raise ValueError(
            f"vertical spacing between spiral ports is too small for the output bend "
            f"(short by {-rem_y:.2f} um); increase n_straight_sections or min_spacing"
        )

    max_length, _, _ = _measure(max_straight)
    if length < min_length or length > max_length:
        action = "decrease" if length < min_length else "increase"
        raise ValueError(
            f"Requested length={length} um is outside the reachable range "
            f"[{min_length:.2f}, {max_length:.2f}] um for "
            f"in_out_port_spacing={in_out_port_spacing} um and "
            f"n_straight_sections={2 * len(spacings)}; "
            f"{action} n_straight_sections or in_out_port_spacing"
        )

    # Total length is strictly monotonically increasing with `straight_length`;
    # bracketed secant with periodic bisection converges below 1 nm in a few steps.
    lo, hi = min_straight, max_straight
    f_lo, f_hi = min_length - length, max_length - length
    if abs(f_lo) <= 1e-6:
        return float(lo)
    if abs(f_hi) <= 1e-6:
        return float(hi)
    for step in range(30):
        if step % 4 == 3 or f_hi == f_lo:
            mid = 0.5 * (lo + hi)
        else:
            mid = lo - f_lo * (hi - lo) / (f_hi - f_lo)
            if not (lo < mid < hi):
                mid = 0.5 * (lo + hi)
        f_mid = _measure(mid)[0] - length
        if abs(f_mid) <= 1e-6 or (hi - lo) <= 1e-7:
            return float(mid)
        if f_mid < 0:
            lo, f_lo = mid, f_mid
        else:
            hi, f_hi = mid, f_mid
    return float(0.5 * (lo + hi))


def spiral_racetrack_fixed_length(
    length: float = 1000.0,
    in_out_port_spacing: float = 150.0,
    n_straight_sections: int = 8,
    min_radius: float | None = 10.0,
    min_spacing: float = 5.0,
    straight: gt.ComponentSpecOrComponent = "straight",
    bend: gt.ComponentSpecOrComponent = "bend_circular",
    bend_s: gt.ComponentSpecOrComponent = "bend_s",
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
    cross_section_s: gf.cross_section.CrossSectionSpec = "",
    *,
    spiral_racetrack: gt.ComponentSpecOrComponent,
) -> gf.Component:
    """Returns Racetrack-Spiral with a specified total length.

    The input and output ports are aligned in y. This class is meant to
    be used for generating interferometers with long waveguide lengths, where
    the most important parameter is the length difference between the arms.

    Args:
        length: total length of the spiral from input to output ports in um.
        in_out_port_spacing: spacing between input and output ports of the spiral in um.
        n_straight_sections: total number of straight sections for the racetrack spiral. Has to be even.
        min_radius: smallest radius in um.
        min_spacing: minimum center-center spacing between adjacent waveguides.
        straight: factory to generate the straight segments.
        bend: factory to generate the bend segments.
        bend_s: factory to generate the s-bend segments.
        cross_section: cross-section of the waveguides.
        cross_section_s: cross-section of the s bend waveguide (optional).

    Notes:
        A racetrack spiral of a fixed total length, as gdsfactory9's
        `spiral_racetrack_fixed_length`.
    """
    cross_section = gf.get_cross_section(cross_section)
    import gdsfactory.routing as routing

    if n_straight_sections < 2 or n_straight_sections % 2 != 0:
        raise ValueError(
            "the number of straight sections has to be a positive even integer"
        )
    xs_s_bend = cross_section_s or cross_section
    spacings = (min_spacing,) * (n_straight_sections // 2)
    straight_length = _req_straight_len(
        length=length,
        in_out_port_spacing=in_out_port_spacing,
        min_radius=min_radius,
        spacings=spacings,
        bend=bend,
        bend_s=bend_s,
        cross_section=cross_section,
        cross_section_s_bend=xs_s_bend,
        spiral_racetrack=spiral_racetrack,
        straight=straight,
    )
    c = gf.Component("spiral_racetrack_fixed_length")
    _spiral = gf.get_cell(spiral_racetrack)(
        min_radius=min_radius,
        straight_length=straight_length,
        spacings=spacings,
        straight=straight,
        bend=bend,
        bend_s=bend_s,
        cross_section=cross_section,
        cross_section_s=xs_s_bend,
        extra_90_deg_bend=True,
    )
    spiral = c << _spiral
    c.info["length"] = _spiral.info["length"]
    c.info["straight_length"] = straight_length
    if spiral.ports["o1"].x > spiral.ports["o2"].x:
        spiral.mirror_x()
    in_wg = c << gf.get_component(
        straight, length=spiral.ports["o1"].x - spiral.xmin, cross_section=cross_section
    )
    if (n_straight_sections // 2) % 2 == 1:
        in_wg.mirror_y()
    in_wg.connect("o1", spiral.ports["o1"])
    c.info["length"] += spiral.ports["o1"].x - spiral.xmin

    o2_x = spiral.ports["o1"].x + in_out_port_spacing
    o2_y = spiral.ports["o1"].y
    routes = routing.route_bundle(
        c,
        spiral.ports["o2"],
        (o2_x, o2_y, 180.0),
        straight=straight,
        bend=bend,
        cross_section=xs_s_bend,
        radius=min_radius,
    )
    if routes:
        route_insts = routes[0].instances
        if route_insts and all("length" in inst.cell.info for inst in route_insts):
            c.info["length"] += sum(
                float(inst.cell.info["length"]) for inst in route_insts
            )
        else:
            c.info["length"] += routes[0].route_length * 0.001
    # Expose the route's last instance port so the netlist links o2, as
    # gdsfactory's positional netlist extraction does.
    target = geometry._dbu(o2_x), geometry._dbu(o2_y)
    end = next(
        (
            p
            for inst in c.insts
            for p in inst.ports
            if (geometry._dbu(p.x), geometry._dbu(p.y)) == target and p.name == "o2"
        ),
        None,
    )
    if end is not None:
        c.add_port("o2", port=end)
    else:
        c.add_port("o2", x=o2_x, y=o2_y, angle=0.0, cross_section=xs_s_bend)
    c.add_port("o1", port=in_wg.ports["o2"])
    return c
