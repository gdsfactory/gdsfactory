"""quantum.resonator: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import numpy as np

import gdsfactory as gf
import gdsfactory.typings as gt
from gdsfactory.component_functions._geometry import electrical_port
from gdsfactory.component_functions.layers import get_layer
from gdsfactory.component_functions.quantum._helpers import _place
from gdsfactory.component_functions.xsections import cpw

__all__ = ["resonator_cpw", "resonator_lumped", "resonator_quarter_wave"]


def _add_meander(
    c: gf.Component,
    run: float,
    radius: float,
    turns: int,
    cross_section: gf.cross_section.CrossSectionSpec,
    port: gf.Port | None = None,
    *,
    bend_circular: gt.ComponentSpecOrComponent,
    straight: gt.ComponentSpecOrComponent,
) -> tuple[gf.Port, gf.Port]:
    """A serpentine of straights and 180-degree bends added to `c`: `turns + 1`
    straight runs stacked with a pitch of `2 * radius`. The first run connects
    its `o1` to `port` when given; the serpentine's `o1` and last `o2` are
    returned."""
    straight_component = gf.get_cell(straight)(length=run, cross_section=cross_section)
    bends = [
        gf.get_cell(bend_circular)(
            angle=angle, radius=radius, cross_section=cross_section
        )
        for angle in (-180.0, 180.0)
    ]
    previous = c << straight_component
    if port is not None:
        previous.connect("o1", port)
    port_in = previous["o1"]
    for i in range(turns):
        bend = (c << bends[i % 2]).connect("o1", previous["o2"])
        previous = (c << straight_component).connect("o1", bend["o2"])
    return port_in, previous["o2"]


def _meander_length(run: float, radius: float, turns: int) -> float:
    """The path length of a serpentine drawn by `_add_meander`."""
    return (turns + 1) * run + turns * np.pi * radius


def resonator_cpw(
    length: float = 1000.0,
    width: float = 10.0,
    gap: float = 6.0,
    meander_pitch: float = 50.0,
    meander_width: float = 200.0,
    coupling_gap: float = 5.0,
    coupling_length: float = 100.0,
    layer_metal: gt.LayerSpec = "WG",
    layer_gap: gt.LayerSpec = "SLAB150",
    port_type: str = "electrical",
    *,
    bend_circular: gt.ComponentSpecOrComponent,
    straight: gt.ComponentSpecOrComponent,
) -> gf.Component:
    """Creates a half-wave coplanar waveguide (CPW) resonator.

    The resonator is a meandered coplanar waveguide: a center conductor on
    ``layer_metal`` flanked by two slots on ``layer_gap`` which are etched out of
    the surrounding ground plane. Both ends are straight coupling arms whose
    slots are widened (or narrowed) to ``coupling_gap`` so the coupling to a
    feedline or qubit can be tuned independently of the resonator impedance.

    Args:
        length: Target length of the meandered section in μm. The number of meander turns is rounded to fit; the length actually drawn is reported in ``component.info["length"]``.
        width: Width of the center conductor in μm.
        gap: Slot width on each side of the center conductor in μm.
        meander_pitch: Pitch between meander runs in μm. Sets the bend radius to ``meander_pitch / 2``.
        meander_width: Span of each meander run in μm. Must exceed ``meander_pitch``.
        coupling_gap: Slot width in the coupling arms in μm.
        coupling_length: Length of each coupling arm in μm.
        layer_metal: Layer for the metal center conductor.
        layer_gap: Layer for the slots etched out of the ground plane.
        port_type: Type of port to add to the component.

    Returns:
        Component: A gdsfactory component with the CPW resonator geometry.

    Notes:
        A coplanar-waveguide resonator about `length` long: a meander of
        straights and half turns, with a coupling arm of `coupling_gap` at each
        end; ports `input` and `output`.
    """
    if meander_width <= meander_pitch:
        raise ValueError(f"{meander_width=} must be larger than {meander_pitch=}")
    if length <= 0:
        raise ValueError(f"{length=} must be positive")
    c = gf.Component("resonator_cpw")
    radius = meander_pitch / 2
    run = meander_width - meander_pitch
    turns = max(0, round((length - run) / (run + np.pi * radius)))
    xs = cpw(width=width, gap=gap, layer_metal=layer_metal, layer_gap=layer_gap)
    run_straight = gf.get_cell(straight)(length=run, cross_section=xs)
    bends = [
        gf.get_cell(bend_circular)(radius=radius, angle=angle, cross_section=xs)
        for angle in (-180.0, 180.0)
    ]
    previous = c << run_straight
    port_in = previous["o1"]
    for i in range(turns):
        bend = (c << bends[i % 2]).connect("o1", previous["o2"])
        previous = (c << run_straight).connect("o1", bend["o2"])
    port_out = previous["o2"]
    if coupling_length > 0:
        arm = gf.get_cell(straight)(
            length=coupling_length,
            cross_section=cpw(
                width=width,
                gap=coupling_gap,
                layer_metal=layer_metal,
                layer_gap=layer_gap,
            ),
        )
        arm_in = (c << arm).connect("o1", port_in)
        arm_out = (c << arm).connect("o1", port_out)
        port_in, port_out = arm_in["o2"], arm_out["o2"]
    c.add_port("input", port=port_in, port_type=port_type)
    c.add_port("output", port=port_out, port_type=port_type)
    c.add_pin("input", ["input"])
    c.add_pin("output", ["output"])
    # gdsfactory flattens here, so the netlist records no instances.
    c.flatten()
    return c


def resonator_quarter_wave(
    length: float = 2500.0,
    width: float = 10.0,
    gap: float = 6.0,
    short_stub_length: float = 50.0,
    coupling_gap: float = 5.0,
    coupling_length: float = 100.0,
    layer_metal: gt.LayerSpec = "WG",
    layer_gap: gt.LayerSpec = "SLAB150",
    port_type: str = "electrical",
    *,
    rectangle: gt.ComponentSpecOrComponent,
) -> gf.Component:
    """Creates a quarter-wave coplanar waveguide resonator.

    A quarter-wave resonator is shorted at one end and has maximum electric field
    at the open end, making it suitable for capacitive coupling.

    Args:
        length: Length of the quarter-wave resonator in μm.
        width: Width of the center conductor in μm.
        gap: Gap width on each side of the center conductor in μm.
        short_stub_length: Length of the shorting stub in μm.
        coupling_gap: Gap for capacitive coupling in μm.
        coupling_length: Length of the coupling region in μm.
        layer_metal: Layer for the metal conductor.
        layer_gap: Layer for the gaps.
        port_type: Type of port to add to the component.

    Returns:
        Component: A gdsfactory component with the quarter-wave resonator geometry.

    Notes:
        A quarter-wave resonator: a `length` line shorted at its east end,
        between ground strips, with a coupling region and port `coupling` at its
        west end.
    """
    c = gf.Component("resonator_quarter_wave")
    c << gf.get_cell(rectangle)(size=(length, width), layer=layer_metal)
    _place(
        c,
        short_stub_length,
        width + 2 * gap,
        layer_metal,
        length,
        -gap,
        rectangle=rectangle,
    )
    ground = length + short_stub_length + 2 * gap
    _place(c, ground, gap, layer_metal, -gap, width, rectangle=rectangle)
    _place(c, ground, gap, layer_metal, -gap, -gap, rectangle=rectangle)
    _place(
        c,
        coupling_length,
        coupling_gap,
        layer_gap,
        -coupling_length,
        width / 2 - coupling_gap / 2,
        rectangle=rectangle,
    )
    electrical_port(
        c,
        "coupling",
        -coupling_length / 2,
        width / 2,
        180,
        coupling_gap,
        get_layer(layer_metal),
        port_type,
    )
    c.add_pin("coupling", ["coupling"])
    return c


def resonator_lumped(
    capacitor_fingers: int = 4,
    capacitor_finger_length: float = 20.0,
    capacitor_finger_gap: float = 2.0,
    capacitor_thickness: float = 5.0,
    inductor_width: float = 2.0,
    inductor_turns: int = 3,
    inductor_radius: float = 20.0,
    inductor_run: float = 60.0,
    coupling_gap: float = 5.0,
    layer_metal: gt.LayerSpec = (1, 0),
    port_type: str = "electrical",
    *,
    bend_circular: gt.ComponentSpecOrComponent,
    interdigital_capacitor: gt.ComponentSpecOrComponent,
    straight: gt.ComponentSpecOrComponent,
) -> gf.Component:
    """Creates a lumped element resonator: an interdigital capacitor in series with a meander inductor.

    The interdigital capacitor and the meander inductor are galvanically
    connected by a straight interconnect, so the component is a two terminal
    series LC with ports on the outer terminal of each element.

    Args:
        capacitor_fingers: Number of fingers in the interdigital capacitor.
        capacitor_finger_length: Length of each capacitor finger in μm.
        capacitor_finger_gap: Gap between capacitor fingers in μm.
        capacitor_thickness: Thickness of capacitor fingers in μm.
        inductor_width: Width of the inductor wire in μm.
        inductor_turns: Number of 180 degree turns in the meander inductor.
        inductor_radius: Bend radius of the meander inductor in μm.
        inductor_run: Length of each straight run of the meander inductor in μm.
        coupling_gap: Length of the interconnect between capacitor and inductor in μm.
        layer_metal: Layer for the metal structures.
        port_type: Type of port to add to the component.

    Returns:
        Component: A gdsfactory component with the lumped resonator geometry.

    Notes:
        A lumped-element resonator: an interdigital capacitor in series with a
        meander inductor, galvanically connected. Ports `input` (the capacitor's
        outer terminal) and `output` (the inductor's).
    """
    if inductor_turns < 0:
        raise ValueError(f"{inductor_turns=} must not be negative")
    c = gf.Component("resonator_lumped")
    xs = gf.rect(get_layer(layer_metal), inductor_width)
    capacitor = gf.get_cell(interdigital_capacitor)(
        fingers=capacitor_fingers,
        finger_length=capacitor_finger_length,
        finger_gap=capacitor_finger_gap,
        thickness=capacitor_thickness,
        layer=layer_metal,
    )
    cap_ref = c << capacitor
    link = (c << gf.get_cell(straight)(length=coupling_gap, cross_section=xs)).connect(
        "o1", cap_ref["e2"], allow_width_mismatch=True, allow_type_mismatch=True
    )
    _, ind_out = _add_meander(
        c,
        run=inductor_run,
        radius=inductor_radius,
        turns=inductor_turns,
        cross_section=xs,
        port=link["o2"],
        bend_circular=bend_circular,
        straight=straight,
    )
    c.add_port("input", port=cap_ref["e1"], port_type=port_type)
    c.add_port("output", port=ind_out, port_type=port_type)
    c.info["resonator_type"] = "lumped"
    c.info["capacitor_fingers"] = capacitor_fingers
    c.info["inductor_turns"] = inductor_turns
    c.info["inductor_radius"] = inductor_radius
    c.info["inductor_length"] = _meander_length(
        inductor_run, inductor_radius, inductor_turns
    )
    c.add_pin("input", ["input"])
    c.add_pin("output", ["output"])
    return c
