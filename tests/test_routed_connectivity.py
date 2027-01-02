"""Tests that ports routed together are recorded as connected in circuits and netlists."""

from __future__ import annotations

import io
import pathlib
from collections import defaultdict, deque
from collections.abc import Callable

import gdsfactory as gf
import pytest


def _graph_from_circuit(
    circuit: dict, *, opaque_instances: tuple[str, ...] = ()
) -> dict[str, set[str]]:
    """Undirected connectivity graph over circuit terminals and route instances.

    - Every net connects all its terminals to one another.
    - Every intermediate (non-opaque) placed instance connects its ports to one
      another so reachability across a chain of 2-port route cells can be
      checked without shorting across the endpoint devices themselves.
    """
    adj: dict[str, set[str]] = defaultdict(set)
    by_instance: dict[str, set[str]] = defaultdict(set)

    def node_of(terminal: dict) -> str:
        if "Port" in terminal:
            inst = terminal["Port"]["instance"]
            port = terminal["Port"]["port"]
            key = f"{inst},{port}"
            by_instance[inst].add(key)
            return key
        if "Interface" in terminal:
            return f"interface:{terminal['Interface']}"
        return str(terminal)

    for net in circuit.get("nets", []):
        nodes = [node_of(t) for t in net.get("terminals", [])]
        for a in nodes:
            for b in nodes:
                if a != b:
                    adj[a].add(b)
    for inst, ports in by_instance.items():
        if inst in opaque_instances:
            continue
        for a in ports:
            for b in ports:
                if a != b:
                    adj[a].add(b)
    return adj


def _are_connected(component: gf.Component, start: str, end: str) -> bool:
    """Whether terminal `start` reaches `end` through the component's recorded circuit."""
    opaque = {
        node.split(",", 1)[0]
        for node in (start, end)
        if "," in node and not node.startswith("interface:")
    }
    adj = _graph_from_circuit(component.get_circuit(), opaque_instances=opaque)
    if start not in adj:
        return False
    seen = {start}
    queue = deque([start])
    while queue:
        cur = queue.popleft()
        if cur == end:
            return True
        for nxt in adj[cur]:
            if nxt not in seen:
                seen.add(nxt)
                queue.append(nxt)
    return False


@pytest.fixture(autouse=True)
def _fresh_store(tmp_path: pathlib.Path) -> None:
    gf.open_store(str(tmp_path / "store"))


def test_route_single_records_chain_and_stale_on_move() -> None:
    c = gf.Component("route_single_conn")
    s1 = c.add_ref(gf.components.straight(length=5), name="s1")
    s2 = c.add_ref(gf.components.straight(length=5), name="s2")
    s2.move((40, 20))

    r = gf.routing.route_single(c, s1.ports["o2"], s2.ports["o1"])
    assert len(r.instances) > 0
    assert _are_connected(c, "s1,o2", "s2,o1")
    assert c.stale_circuit_nets() == []
    assert len(c.get_circuit()["nets"]) == len(r.instances) + 1

    # Netlist round-trips through from_yaml.
    nl = c.get_netlist()
    assert len(nl["nets"]) == len(r.instances) + 1
    rebuilt = gf.read.from_yaml(nl)
    assert len(rebuilt.get_netlist()["nets"]) == len(nl["nets"])

    # Moving a routed instance after routing flags a stale net while keeping the net.
    s1.movex(5.0)
    assert c.stale_circuit_nets()
    assert _are_connected(c, "s1,o2", "s2,o1")


def test_planned_tapers_link_the_real_endpoints() -> None:
    c = gf.Component()
    s1 = c.add_ref(gf.c.straight(width=1), name="s1")
    s2 = c.add_ref(gf.c.straight(width=1), name="s2")
    s2.movex(120)
    route = gf.routing.route_single(
        c, s1.ports["o2"], s2.ports["o1"], cross_section="strip"
    )
    assert len(route.instances) == 1
    assert route.start.center == (20, 0)
    assert route.end.center == (110, 0)
    assert _are_connected(c, "s1,o2", "s2,o1")
    assert len(c.get_circuit()["nets"]) == 4
    assert c.stale_circuit_nets() == []


def test_route_single_zero_length_records_direct_connection() -> None:
    c = gf.Component("route_single_zero")
    s1 = c.add_ref(gf.components.straight(length=5), name="s1")
    s2 = c.add_ref(gf.components.straight(length=5), name="s2")
    s2.move((5, 0))

    r = gf.routing.route_single(c, s1.ports["o2"], s2.ports["o1"])
    assert len(r.instances) == 0
    assert _are_connected(c, "s1,o2", "s2,o1")
    assert c.stale_circuit_nets() == []


def test_route_single_wire_corner_records_chain_without_stale_nets() -> None:
    c = gf.Component("route_wire_corner")
    p1 = c.add_ref(gf.components.pad(), name="p1")
    p2 = c.add_ref(gf.components.pad(), name="p2")
    p2.move((200, 150))

    r = gf.routing.route_single(
        c, p1.ports["e3"], p2.ports["e1"], cross_section="metal_routing", radius=0.0
    )
    assert len(r.instances) >= 3
    assert _are_connected(c, "p1,e3", "p2,e1")
    assert c.stale_circuit_nets() == []


def test_route_bundle_records_connections_and_honors_sort_ports() -> None:
    c = gf.Component("route_bundle_sorted")
    a = c.add_ref(gf.components.mmi1x2(), name="a")
    b = c.add_ref(gf.components.mmi1x2(), name="b")
    b.move((80, 0))
    b.mirror()

    # Pass reversed target ports with sort_ports=True: top should pair with top,
    # bottom with bottom.
    gf.routing.route_bundle(
        c,
        [a.ports["o2"], a.ports["o3"]],
        [b.ports["o3"], b.ports["o2"]],
        sort_ports=True,
    )
    assert c.stale_circuit_nets() == []
    # o2 is at +y, o3 is at -y on both a and mirrored b.
    assert _are_connected(c, "a,o2", "b,o2")
    assert _are_connected(c, "a,o3", "b,o3")
    assert not _are_connected(c, "a,o2", "b,o3")


def test_route_single_and_bundle_electrical_record_direct_nets() -> None:
    c = gf.Component("route_single_elec")
    p1 = c.add_ref(gf.components.pad(), name="p1")
    p2 = c.add_ref(gf.components.pad(), name="p2")
    p2.move((200, 150))

    gf.routing.route_single_electrical(
        c, p1.ports["e3"], p2.ports["e1"], width=10, layer=(49, 0)
    )
    assert _are_connected(c, "p1,e3", "p2,e1")
    assert c.stale_circuit_nets() == []
    assert len(c.get_circuit()["nets"]) == 1

    # Moving after routing reports stale.
    p1.movex(10)
    assert c.stale_circuit_nets() == ["p1,e3"]

    # Bundle electrical with sort_ports=True and filtered ports.
    c2 = gf.Component("route_bundle_elec")
    pa = c2.add_ref(gf.components.pad_array90(columns=2), name="pa")
    pb = c2.add_ref(gf.components.pad_array270(columns=2), name="pb")
    pb.move((0, 250))

    p_bot = list(pa.ports.filter(orientation=90))
    p_top = list(reversed(list(pb.ports.filter(orientation=270))))
    assert len(p_bot) == 2 and len(p_top) == 2
    gf.routing.route_bundle_electrical(
        c2, p_bot, p_top, width=10, layer=(49, 0), sort_ports=True
    )
    assert c2.stale_circuit_nets() == []
    assert len(c2.get_circuit()["nets"]) == 2
    # Each bottom pad connects to the directly opposing top pad.
    assert _are_connected(c2, "pa,e11", "pb,e11")
    assert _are_connected(c2, "pa,e12", "pb,e12")
    assert not _are_connected(c2, "pa,e11", "pb,e12")


def test_route_polygon_fallback_and_interface_ports() -> None:
    c = gf.Component("route_iface")
    s = c.add_ref(gf.components.straight(length=5), name="s")
    s.move((20, 0))
    p_in = c.add_port("in", center=(0, 0), orientation=0, cross_section="strip")
    p_out = c.add_port("out", center=(50, 0), orientation=180, cross_section="strip")

    for a, b in ((p_in, s.ports["o1"]), (s.ports["o2"], p_out)):
        gf.route(c, gf.Spine(gf.route_spine(a, b), a, b))
    assert c.stale_circuit_nets() == []
    assert _are_connected(c, "interface:in", "s,o1")
    assert _are_connected(c, "s,o2", "interface:out")

    # Interface-to-interface direct polygon route.
    c2 = gf.Component("route_iface_to_iface")
    a = c2.add_port("a", center=(0, 0), orientation=0, cross_section="strip")
    b = c2.add_port("b", center=(30, 0), orientation=180, cross_section="strip")
    gf.route(c2, gf.Spine(gf.route_spine(a, b), a, b))
    assert c2.stale_circuit_nets() == []
    assert _are_connected(c2, "interface:a", "interface:b")


def test_route_passes_record_the_chain_out_of_spine_order() -> None:
    """A materializer that places all bends first, then all straights, still
    records the route's chain: each pass links what it places."""
    from gdsfactory._materializers import place_bends_at_corners, place_straights

    def bends_then_straights(
        component: gf.Component, spines: list[gf.Spine]
    ) -> list[gf.Spine]:
        spines = place_bends_at_corners(
            component, spines, gf.components.bend_euler(radius=10)
        )
        return place_straights(component, spines, gf.components.straight)

    c = gf.Component("route_unordered_mat")
    s1 = c.add_ref(gf.components.straight(length=5), name="s1")
    s2 = c.add_ref(gf.components.straight(length=5), name="s2")
    s2.move((50, 30))

    a, b = s1.ports["o2"], s2.ports["o1"]
    gf.route(
        c, gf.Spine(gf.routing.route_manhattan(a, b, 10.0), a, b), bends_then_straights
    )
    assert _are_connected(c, "s1,o2", "s2,o1")
    assert c.stale_circuit_nets() == []
    # One link per join: the route's cells plus one.
    assert len(c.get_circuit()["nets"]) == len(list(c.insts)) - 2 + 1


def test_route_falls_back_to_geometry_for_a_materializer_that_links_nothing() -> None:
    """A materializer that places cells itself, without the passes, records no
    links; `gf.route` recovers the chain from coincident ports instead."""

    def by_hand(component: gf.Component, spines: list[gf.Spine]) -> None:
        for spine in spines:
            (x0, y0), (x1, _) = spine.points[0], spine.points[-1]
            component.add_ref(gf.components.straight(length=x1 - x0), x=x0, y=y0)

    c = gf.Component("route_by_hand")
    s1 = c.add_ref(gf.components.straight(length=5), name="s1")
    s2 = c.add_ref(gf.components.straight(length=5), name="s2")
    s2.move((40, 0))
    a, b = s1.ports["o2"], s2.ports["o1"]
    gf.route(c, gf.Spine([a.center, b.center], a, b), by_hand)
    assert _are_connected(c, "s1,o2", "s2,o1")
    assert c.stale_circuit_nets() == []


def test_a_polygon_taper_links_through_its_virtual_cut() -> None:
    """`place_taper_polygon` cuts the spine where no cell is placed; the cut is
    one free `gf.Port` both pieces share, so the sweep either side still joins
    the route's two real ports."""
    from functools import partial

    from gdsfactory._materializers import (
        chain,
        place_extrude,
        place_taper_polygon,
    )

    metal = chain(
        partial(
            place_taper_polygon, taper=lambda a, b: abs(a.width - b.width), at="start"
        ),
        place_extrude,
    )
    c = gf.Component("route_polygon_taper")
    p1 = c.add_ref(gf.components.pad(), name="p1")
    p2 = c.add_ref(gf.components.pad(), name="p2")
    p2.move((400, 150))
    a, b = p1.ports["e3"], p2.ports["e1"]
    wire = gf.get_cross_section("metal_routing")
    end = gf.Port(center=b.center, orientation=0.0, cross_section=wire)
    gf.route(c, gf.Spine(gf.route_spine(a, b), a, end), metal)
    # The free end has no cell behind it, so nothing is recorded to it.
    assert c.get_circuit().get("nets", []) == []

    c2 = gf.Component("route_polygon_taper_ports")
    q1 = c2.add_ref(gf.components.pad(), name="q1")
    q2 = c2.add_ref(gf.components.pad(size=(10.0, 10.0)), name="q2")
    q2.move((400, 150))
    a, b = q1.ports["e3"], q2.ports["e1"]
    gf.route(c2, gf.Spine(gf.route_spine(a, b), a, b), metal)
    assert _are_connected(c2, "q1,e3", "q2,e1")
    assert len(c2.get_circuit()["nets"]) == 1


def test_route_quad_records_connection() -> None:
    c = gf.Component("route_quad_conn")
    p1 = c.add_ref(gf.components.pad(), name="p1")
    p2 = c.add_ref(gf.components.pad(), name="p2")
    p2.move((200, 120))

    gf.routing.route_quad(c, p1.ports["e3"], p2.ports["e1"], layer=(49, 0))
    assert _are_connected(c, "p1,e3", "p2,e1")
    assert c.stale_circuit_nets() == []


def test_route_sbend_single_and_bundle_record_both_ends() -> None:
    c1 = gf.Component("route_single_sbend_conn")
    s1 = c1.add_ref(gf.components.straight(length=5), name="s1")
    s2 = c1.add_ref(gf.components.straight(length=5), name="s2")
    s2.move((35, 10))
    gf.routing.route_single_sbend(
        c1,
        s1.ports["o2"],
        s2.ports["o1"],
        start_straight_length=2.0,
        end_straight_length=2.0,
    )
    assert _are_connected(c1, "s1,o2", "s2,o1")
    assert c1.stale_circuit_nets() == []

    c2 = gf.Component("route_bundle_sbend_conn")
    a = c2.add_ref(gf.components.mmi1x2(), name="a")
    b = c2.add_ref(gf.components.mmi1x2(), name="b")
    b.move((60, 10))
    b.mirror()
    gf.routing.route_bundle_sbend(
        c2, [a.ports["o2"], a.ports["o3"]], [b.ports["o2"], b.ports["o3"]]
    )
    assert _are_connected(c2, "a,o2", "b,o2")
    assert _are_connected(c2, "a,o3", "b,o3")
    assert c2.stale_circuit_nets() == []


def test_route_dubins_and_all_angle_and_sharp_record_connections() -> None:
    # Dubins
    c_dubins = gf.Component("route_dubins_conn")
    s1 = c_dubins.add_ref(gf.components.straight(length=5), name="s1")
    s2 = c_dubins.add_ref(gf.components.straight(length=5), name="s2")
    s2.move((40, 25))
    gf.routing.route_dubins(
        c_dubins, s1.ports["o2"], s2.ports["o1"], gf.cross_section.strip()
    )
    assert _are_connected(c_dubins, "s1,o2", "s2,o1")
    assert c_dubins.stale_circuit_nets() == []

    # All-angle
    c_aa = gf.Component("route_aa_conn")
    a = c_aa.add_ref(gf.components.mmi1x2(), name="a")
    b = c_aa.add_ref(gf.components.mmi1x2(), name="b")
    b.move((80, 30))
    b.rotate(150)
    gf.routing.route_bundle_all_angle(
        c_aa, [a.ports["o2"], a.ports["o3"]], [b.ports["o2"], b.ports["o3"]]
    )
    assert _are_connected(c_aa, "a,o2", "b,o2")
    assert _are_connected(c_aa, "a,o3", "b,o3")
    assert c_aa.stale_circuit_nets() == []

    # Sharp
    c_sharp = gf.Component("route_sharp_conn")
    p1 = c_sharp.add_ref(gf.components.pad(), name="p1")
    p2 = c_sharp.add_ref(gf.components.pad(), name="p2")
    p2.move((400, -200))
    gf.routing.route_sharp(c_sharp, p1.ports["e4"], p2.ports["e1"], path_type="L")
    assert _are_connected(c_sharp, "p1,e4", "p2,e1")
    assert c_sharp.stale_circuit_nets() == []


def test_route_astar_records_connections() -> None:
    c_astar = gf.Component("route_astar_conn")
    a1 = c_astar.add_ref(gf.components.straight(length=5), name="a1")
    a2 = c_astar.add_ref(gf.components.straight(length=5), name="a2")
    a2.move((40, 30))
    gf.routing.route_astar(c_astar, a1.ports["o2"], a2.ports["o1"], resolution=2)
    assert _are_connected(c_astar, "a1,o2", "a2,o1")
    assert c_astar.stale_circuit_nets() == []


@pytest.mark.parametrize(
    ("device", "options"),
    [
        ("ring_double", {}),
        ("mmi2x2", {"route_width": 0.8, "fanout_length": 100}),
        ("ring_double", {"grating_indices": [2, 0, 3, 1]}),
        ("mmi1x2", {"waypoints": [(40, -40), (40, -70)], "fanout_length": 130}),
        ("crossing", {"excluded_ports": ["o1"]}),
        ("mzi", {}),
    ],
)
def test_fiber_names_follow_connections(device: str, options: dict) -> None:
    """Trace through the gratings and route cells, keeping the device opaque."""
    child = gf.get_component(device)
    c = gf.routing.add_fiber_array(child, with_loopback=False, **options)
    ref = next(i for i in c.insts if i.cell.name == child.name)
    expected = [
        p.name for p in child.ports if p.name not in options.get("excluded_ports", ())
    ]
    assert [p.name for p in c.ports] == expected
    for name in expected:
        assert _are_connected(c, f"interface:{name}", f"{ref.name},{name}")
    assert c.stale_circuit_nets() == []


def test_fiber_array_rejects_the_same_port_selected_twice() -> None:
    with pytest.raises(
        ValueError, match="Could not match each routed port to a distinct grating"
    ):
        gf.routing.add_fiber_array(
            gf.c.straight(),
            select_ports=lambda ports: [ports["o1"]] * 2,
            with_loopback=False,
        )


@pytest.mark.parametrize(
    ("names", "options", "expected"),
    [
        (("r_e4", "l_e4"), {}, ("r_e4", "l_e4")),
        (("l_e4", "r_e4"), {"grating_indices": [1, 0]}, ("l_e4", "r_e4")),
        (("r_e4", "l_e4"), {"excluded_ports": ["r_e4"]}, ("l_e4",)),
    ],
)
def test_pad_names_follow_connections(
    names: tuple[str, ...], options: dict, expected: tuple[str, ...]
) -> None:
    child = gf.c.straight_heater_metal()
    c = gf.routing.add_pads_bot(child, port_names=names, fanout_length=85, **options)
    ref = next(i for i in c.insts if i.cell.name == child.name)
    assert c.circuit_report()["unknown_targets"] == []
    assert tuple(p.name for p in c.ports if p.name in names) == expected
    for name in (*expected, "o1", "o2"):
        assert _are_connected(c, f"interface:{name}", f"{ref.name},{name}")
    assert c.stale_circuit_nets() == []


def test_top_pad_row_reaches_the_placed_device() -> None:
    child = gf.c.straight_heater_metal()
    names = ("r_e2", "l_e2")
    c = gf.routing.add_pads_top(child, port_names=names, fanout_length=85)
    (row,) = c.insts
    ref = next(i for i in row.cell.insts if i.cell.name == child.name)
    for name in names:
        assert _are_connected(c, f"interface:{name}", f"{row.name},{name}")
        assert _are_connected(row.cell, f"interface:{name}", f"{ref.name},{name}")


def test_higher_level_wrappers_record_connections() -> None:
    # add_fiber_array
    fa = gf.routing.add_fiber_array(gf.components.straight(length=20))
    assert len(fa.get_circuit()["nets"]) > 0
    assert fa.stale_circuit_nets() == []

    # add_electrical_pads_top, add_electrical_pads_shortest, add_electrical_pads_top_dc
    for wrapper in (
        gf.routing.add_electrical_pads_top,
        gf.routing.add_electrical_pads_shortest,
        gf.routing.add_electrical_pads_top_dc,
    ):
        c = wrapper(gf.components.straight_heater_metal())
        assert len(c.get_circuit()["nets"]) > 0, wrapper.__name__
        assert c.stale_circuit_nets() == [], wrapper.__name__

    # Built-in routed components
    assert len(gf.components.loop_mirror().get_netlist()["nets"]) == 7
    assert len(gf.components.splitter_tree().get_netlist()["nets"]) == 14
    assert len(gf.components.grating_coupler_loss().get_netlist()["nets"]) == 24
    assert (
        len(gf.components.edge_coupler_array_with_loopback().get_netlist()["nets"]) == 8
    )
    assert len(gf.components.mzi_pads_center().get_netlist()["nets"]) == 4


def test_routing_to_coordinate_tuples_or_foreign_ports_records_no_unknown_targets() -> (
    None
):
    c = gf.Component("route_to_side")
    ref = c.add_ref(gf.components.mmi1x2(), name="mmi")
    gf.routing.route_ports_to_x(c, list(ref.ports), gf.cross_section.strip(), x="east")
    report = c.circuit_report()
    assert report["unknown_targets"] == []
    assert report["stale_nets"] == []

    c2 = gf.Component("route_south")
    ref2 = c2.add_ref(gf.components.mmi1x2(), name="mmi")
    gf.routing.route_south(c2, ref2)
    report2 = c2.circuit_report()
    assert report2["unknown_targets"] == []
    assert report2["stale_nets"] == []


def _crossing_materializer() -> Callable[
    [gf.Component, list[gf.Spine]], list[gf.Spine] | None
]:
    """Crossings, then bends, then straights: a chain that reads across spines."""
    from functools import partial

    from gdsfactory._materializers import (
        chain,
        place_bends_at_corners,
        place_crossings,
        place_straights,
    )

    return chain(
        partial(place_crossings, crossing=lambda angle: gf.components.crossing()),
        partial(
            place_bends_at_corners,
            bend=gf.components.bend_euler(radius=5),
            bend_reflected=gf.components.bend_euler(radius=5, angle=-90),
        ),
        partial(place_straights, straight=gf.components.straight),
    )


def test_route_materializes_several_routes_in_one_call() -> None:
    """`gf.route` hands every spine to the materializer at once, so a crossing
    pass crosses two routes; each route records its connectivity through its
    own axis of the crossing."""
    seen = []
    crossed = _crossing_materializer()

    def materializer(c: gf.Component, spines: list[gf.Spine]) -> list[gf.Spine] | None:
        seen.append(len(spines))
        return crossed(c, spines)

    c = gf.Component("route_many_crossing")
    a1 = c.add_ref(gf.components.straight(length=5), name="a1")
    a2 = c.add_ref(gf.components.straight(length=5), name="a2")
    b1 = c.add_ref(gf.components.straight(length=5), name="b1")
    b2 = c.add_ref(gf.components.straight(length=5), name="b2")
    a1.move((-5, 0))
    a2.move((100, 20))
    b1.move((-5, 20))
    b2.move((100, 0))
    spine_a = [(0, 0), (60, 0), (60, 20), (100, 20)]
    spine_b = [(0, 20), (30, 20), (30, -20), (75, -20), (75, 0), (100, 0)]

    gf.route(
        c,
        [
            gf.Spine(spine_a, a1.ports["o2"], a2.ports["o1"]),
            gf.Spine(spine_b, b1.ports["o2"], b2.ports["o1"]),
        ],
        materializer,
    )

    assert seen == [2]
    crossings = [inst for inst in c.insts if inst.cell.function_name == "crossing"]
    assert len(crossings) == 1
    assert _are_connected(c, "a1,o2", "a2,o1")
    assert _are_connected(c, "b1,o2", "b2,o1")
    assert c.stale_circuit_nets() == []
    # Every arm of the crossing is joined into the route it lies on.
    crossing = crossings[0].name
    terminals = {
        (t["Port"]["instance"], t["Port"]["port"])
        for net in c.get_circuit()["nets"]
        for t in net["terminals"]
        if "Port" in t
    }
    assert {(crossing, p) for p in ("o1", "o2", "o3", "o4")} <= terminals


# How many spines each call of the counting materializer received (module
# level: a declared materializer cannot capture a local list).
_COUNTED: list[int] = []


def test_route_bundle_hands_the_whole_bundle_to_a_materializer() -> None:
    """`route_bundle(config=…)` runs a declared materializer once over the
    bundle's spines, and still reports each route's own instances."""
    from functools import partial

    from gdsfactory._materializers import (
        chain,
        place,
        place_bends_at_corners,
        place_straights,
    )

    _COUNTED.clear()

    @gf.materializer(name="test_routed_connectivity.counting")
    def counting(
        c: gf.Component, spines: list[gf.Spine], radius: float = 10.0
    ) -> list[gf.Spine]:
        _COUNTED.append(len(spines))
        xs = spines[0].start.cross_section
        return place(
            c,
            chain(
                partial(
                    place_bends_at_corners,
                    bend=gf.components.bend_euler(radius=radius, cross_section=xs),
                    bend_reflected=gf.components.bend_euler(
                        radius=radius, angle=-90, cross_section=xs
                    ),
                ),
                partial(place_straights, straight=gf.components.straight),
            ),
            spines,
        )

    c = gf.Component("route_bundle_one_call")
    a = c.add_ref(gf.components.mmi1x2(), name="a")
    b = c.add_ref(gf.components.mmi1x2(), name="b")
    b.move((120, 60))
    b.mirror()
    routes = gf.routing.route_bundle(
        c,
        [a.ports["o2"], a.ports["o3"]],
        [b.ports["o2"], b.ports["o3"]],
        config=counting.configure(),
        sort_ports=True,
    )

    assert _COUNTED == [2]
    assert all(len(route.instances) > 0 for route in routes)
    assert not set(routes[0].instances) & set(routes[1].instances)
    assert _are_connected(c, "a,o2", "b,o2")
    assert _are_connected(c, "a,o3", "b,o3")
    assert c.stale_circuit_nets() == []


def test_a_spine_end_must_sit_on_its_endpoint() -> None:
    """A spine's end ports are where its polyline starts and ends."""
    c = gf.Component("route_misplaced_end")
    s = c.add_ref(gf.components.straight(length=5), name="s")
    with pytest.raises(ValueError, match="not at its endpoint"):
        gf.Spine([(0, 0), (10, 0)], s.ports["o2"], s.ports["o2"])
    with pytest.raises(TypeError, match="takes a gf.Spine"):
        gf.route(c, s.ports["o1"], s.ports["o2"])


def test_reusing_a_spine_across_components_does_not_leak_links() -> None:
    """Free-port link state is scoped per component, so reusing one Spine
    across components cannot leak groups or short-circuit ports."""
    from functools import partial

    from gdsfactory._materializers import place_straights

    xs = gf.get_cross_section("strip")
    spine = gf.Spine([(0, 0), (50, 0)], xs, xs)
    assert spine.start.is_free and spine.end.is_free

    c1 = gf.Component("reuse_spine_1")
    gf.route(c1, spine)  # links spine.start <-> spine.end on c1

    c2 = gf.Component("reuse_spine_2")
    gf.route(c2, spine, partial(place_straights, straight=gf.components.straight))
    # Must not short-circuit the placed straight's o1 directly to its o2.
    assert c2.get_circuit().get("nets", []) == []


def test_foreign_port_on_free_cut_does_not_poison_contraction() -> None:
    """A bare `gf.Port` contracts links between owned ports, and a foreign
    component's port linked to it does not poison contraction."""
    from gdsfactory._materializers import link

    other = gf.Component("foreign_owner")
    foreign_ref = other.add_ref(gf.components.straight(length=5), name="f")
    foreign = foreign_ref.ports["o1"]
    assert not foreign.is_free

    c = gf.Component("foreign_port_free_cut")
    s1 = c.add_ref(gf.components.straight(length=5), name="s1")
    s2 = c.add_ref(gf.components.straight(length=5), name="s2")
    s2.move((20, 0))
    xs = s1.ports["o2"].cross_section

    v = gf.Port(center=(10, 0), orientation=0.0, cross_section=xs)
    assert v.is_free
    link(c, s1.ports["o2"], v)
    link(c, foreign, v)
    link(c, v, s2.ports["o1"])
    assert _are_connected(c, "s1,o2", "s2,o1")

    # Merging two free ports when each holds a foreign port at the tail.
    c2 = gf.Component("foreign_port_free_merge")
    a = c2.add_ref(gf.components.straight(length=5), name="a")
    b = c2.add_ref(gf.components.straight(length=5), name="b")
    b.move((20, 0))
    v1 = gf.Port(center=(10, 0), orientation=0.0, cross_section=xs)
    v2 = gf.Port(center=(15, 0), orientation=0.0, cross_section=xs)
    link(c2, a.ports["o2"], v1)
    link(c2, foreign, v1)
    link(c2, b.ports["o1"], v2)
    link(c2, foreign, v2)
    link(c2, v1, v2)
    assert _are_connected(c2, "a,o2", "b,o1")


def test_nested_route_in_child_cell_does_not_defeat_geometric_fallback() -> None:
    """A non-linking materializer placing a cell that internally called
    `gf.route` still gets the geometric fallback on the outer component."""

    def by_hand_with_nested_route(
        component: gf.Component, spines: list[gf.Spine]
    ) -> None:
        for spine in spines:
            (x0, y0), (x1, _) = spine.points[0], spine.points[-1]
            inner = gf.Component(f"inner_{x0}_{x1}")
            p1 = inner.add_port(
                "o1", center=(0, 0), orientation=180, cross_section="strip"
            )
            p2 = inner.add_port(
                "o2", center=(x1 - x0, 0), orientation=0, cross_section="strip"
            )
            gf.route(inner, gf.Spine([p1.center, p2.center], p1, p2))
            component.add_ref(inner, x=x0, y=y0)

    c = gf.Component("nested_route_fallback")
    s1 = c.add_ref(gf.components.straight(length=5), name="s1")
    s2 = c.add_ref(gf.components.straight(length=5), name="s2")
    s2.move((40, 0))
    a, b = s1.ports["o2"], s2.ports["o1"]
    gf.route(c, gf.Spine([a.center, b.center], a, b), by_hand_with_nested_route)
    assert _are_connected(c, "s1,o2", "s2,o1")
    assert c.stale_circuit_nets() == []


def test_bends_and_straights_falls_back_per_spine_in_a_multi_spine_batch() -> None:
    """If one spine in a `bends_and_straights` batch places a cell with fewer
    than two route ports, that spine still records connectivity even though an
    earlier spine already called `link`."""
    import json

    from gdsfactory._materializers import bends_and_straights
    from gdsfactory._params import _param

    @gf.cell
    def straight_maybe_portless(length: float = 10.0) -> gf.Component:
        cell = gf.Component(f"box_{length}")
        cell.add_polygon(
            [(0, -0.25), (length, -0.25), (length, 0.25), (0, 0.25)], (1, 0)
        )
        if length < 20.0:
            cell.add_port("o1", center=(0, 0), orientation=180, cross_section="strip")
            cell.add_port(
                "o2", center=(length, 0), orientation=0, cross_section="strip"
            )
        return cell

    c = gf.Component("bends_and_straights_partial_fallback")
    a1 = c.add_ref(gf.components.straight(length=5), name="a1")
    a2 = c.add_ref(gf.components.straight(length=5), name="a2")
    a2.move((15, 0))  # 10 um span -> 2 ports
    b1 = c.add_ref(gf.components.straight(length=5), name="b1")
    b2 = c.add_ref(gf.components.straight(length=5), name="b2")
    b1.move((0, 20))
    b2.move((35, 20))  # 30 um span -> 0 ports

    s_a = gf.Spine(
        [a1.ports["o2"].center, a2.ports["o1"].center], a1.ports["o2"], a2.ports["o1"]
    )
    s_b = gf.Spine(
        [b1.ports["o2"].center, b2.ports["o1"].center], b1.ports["o2"], b2.ports["o1"]
    )
    encoded = json.dumps(_param(straight_maybe_portless))
    bend_encoded = json.dumps(_param(gf.components.bend_euler))
    gf.route(
        c,
        [s_a, s_b],
        lambda comp, spines: bends_and_straights(
            comp, spines, straight=encoded, bend=bend_encoded
        ),
    )
    assert _are_connected(c, "a1,o2", "a2,o1")
    assert _are_connected(c, "b1,o2", "b2,o1")


def test_route_single_with_reversed_waypoints_records_connectivity() -> None:
    """Caller `waypoints` running from `port2` to `port1` still connect the two ports."""
    c = gf.Component("route_reversed_waypoints")
    s1 = c.add_ref(gf.components.straight(length=5), name="s1")
    s2 = c.add_ref(gf.components.straight(length=5), name="s2")
    s2.move((40, 0))
    a, b = s1.ports["o2"], s2.ports["o1"]
    gf.routing.route_single(c, a, b, waypoints=[b.center, a.center])
    assert _are_connected(c, "s1,o2", "s2,o1")
    assert c.stale_circuit_nets() == []


def test_sbend_on_width_changing_spine_records_connectivity() -> None:
    """`place_sbends` accepts a cell on either of a transition spine's profiles,
    leaving the width change to `place_tapers` and linking the whole chain."""
    from functools import partial

    from gdsfactory._materializers import (
        chain,
        place_sbends,
        place_straights,
        place_tapers,
    )

    narrow = gf.cross_section.strip(width=0.5)
    wide = gf.cross_section.strip(width=2.0)

    def sbend(offset: float) -> gf.Component:
        return gf.components.bend_s(
            size=(max(4.0 * abs(offset), 10.0), offset), cross_section=narrow
        )

    def transition(a: gf.CrossSection, b: gf.CrossSection) -> gf.Component:
        return gf.components.taper_cross_section(
            cross_section1=a, cross_section2=b, length=10.0
        )

    mat = chain(
        partial(place_sbends, sbend=sbend, max_offset=20.0),
        partial(place_tapers, transition=transition),
        partial(place_straights, straight=gf.components.straight),
    )

    c = gf.Component("sbend_transition_route")
    s1 = c.add_ref(gf.components.straight(length=5, cross_section=narrow), name="s1")
    s2 = c.add_ref(gf.components.straight(length=5, cross_section=wide), name="s2")
    s2.move((60, 8))
    a, b = s1.ports["o2"], s2.ports["o1"]
    pts = [(5.0, 0.0), (25.0, 0.0), (25.0, 8.0), (60.0, 8.0)]
    gf.route(c, gf.Spine(pts, a, b), mat)

    names = [inst.cell.function_name for inst in c.insts]
    assert "bend_s" in names
    assert "taper_cross_section" in names
    assert _are_connected(c, "s1,o2", "s2,o1")
    assert c.stale_circuit_nets() == []


def test_a_routed_net_does_not_move_the_instances_it_joins(
    tmp_path: pathlib.Path,
) -> None:
    """A connection places the instance it names, so only touching ports are one."""
    c = gf.Component()
    a = c.add_ref(gf.components.pad(), name="a")
    b = c.add_ref(gf.components.pad(), name="b")
    d = c.add_ref(gf.components.pad(), name="d")
    b.move((300, 50))
    d.connect("e3", a.ports["e1"])
    gf.routing.route_quad(c, a.ports["e3"], b.ports["e1"], layer=(49, 0))

    netlist = c.get_netlist(on_dangling_port="ignore")
    assert netlist["connections"] == {"a,e1": "d,e3"}
    assert list(netlist["nets"]) == [
        {"p1": "a,e1", "p2": "d,e3"},
        {"p1": "a,e3", "p2": "b,e1"},
    ]

    # A recorded circuit keeps the placements, but not the child port geometry
    # or the route polygon. Neither pair can safely override a placement.
    with (tmp_path / "pads.json").open("w") as handle:
        c.write_circuit(handle)
    circuit = gf.read_circuit("pads")
    flat = circuit.get_netlist()
    assert not flat.get("connections")
    assert list(flat["nets"]) == list(netlist["nets"])
    component_yaml = io.StringIO()
    c.write_netlist(component_yaml)
    circuit_yaml = io.StringIO()
    circuit.write_netlist(circuit_yaml)
    for source in (netlist, flat, component_yaml.getvalue(), circuit_yaml.getvalue()):
        rebuilt = gf.read.from_yaml(source)
        assert _are_connected(rebuilt, "a,e1", "d,e3")
        assert _are_connected(rebuilt, "a,e3", "b,e1")
        assert [rebuilt.insts[key].dtrans.disp.x for key in "abd"] == [0, 300, -100]
        assert rebuilt.insts["b"].dtrans.disp.y == 50

    netlist["placements"] = {
        "b": {"x": 300, "y": 50},
        "d": {"x": -100, "y": 0},
    }
    rebuilt = gf.read.from_yaml(netlist)
    assert rebuilt.insts["b"].dtrans.disp.x - rebuilt.insts["a"].dtrans.disp.x == 300


@pytest.mark.parametrize("name", ["b", "z"])
def test_a_net_does_not_move_a_connected_instance(name: str) -> None:
    pad = {"component": "pad"}
    netlist = {
        "instances": {"a": pad, name: pad, "c": pad},
        "connections": {f"{name},e1": "c,e3"},
        "nets": [
            {"p1": "a,e3", "p2": f"{name},e1"},
            {"p1": f"{name},e1", "p2": "c,e3"},
        ],
        "placements": {
            "a": {"x": 0, "y": 0},
            name: {"x": 7, "y": 7},
            "c": {"x": 500, "y": 0},
        },
    }
    placed = gf.read.from_yaml(netlist).insts
    assert [placed[key].dtrans.disp.x for key in ("a", name, "c")] == [0, 600, 500]


def test_every_connection_to_one_port_places_its_instance() -> None:
    pad = {"component": "pad"}
    netlist = {
        "instances": {"a": pad, "b": pad, "c": pad},
        "connections": {"b,e1": "a,e3", "c,e1": "a,e3"},
    }
    placed = gf.read.from_yaml(netlist).insts
    assert [placed[key].dtrans.disp.x for key in "abc"] == [0, 100, 100]
