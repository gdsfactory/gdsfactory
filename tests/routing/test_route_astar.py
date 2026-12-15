from __future__ import annotations

from functools import partial
import importlib

import numpy as np
import pytest

import gdsfactory as gf
from gdsfactory.typings import ComponentSpec

route_astar_module = importlib.import_module("gdsfactory.routing.route_astar")


def test_route_astar_accepts_cross_section_kwargs() -> None:
    c = gf.Component()
    straight = gf.components.straight(width=1)
    left = c << straight
    right = c << straight
    right.move((80, 0))

    route = gf.routing.route_astar(
        component=c,
        port1=left.ports["o2"],
        port2=right.ports["o1"],
        cross_section="strip",
        radius=5,
        width=1,
        resolution=10,
        distance=5,
        bend=gf.components.bend_euler,
    )

    assert route.length > 0


def test_count_bends_skips_duplicate_points_and_handles_non_manhattan() -> None:
    waypoints = [
        gf.kdb.DPoint(0, 0),
        gf.kdb.DPoint(0, 0),
        gf.kdb.DPoint(1, 1),
        gf.kdb.DPoint(2, 2),
        gf.kdb.DPoint(2, 3),
    ]

    assert route_astar_module.count_bends(waypoints) == 1


@pytest.mark.parametrize(
    ("cross_section", "bend"),
    [("strip", "bend_euler"), ("metal_routing", "wire_corner")],
)
def test_route_astar_default_bend(cross_section: str, bend: str) -> None:
    c = gf.Component()
    straight = gf.components.straight(cross_section=cross_section)
    left = c << straight
    right = c << straight
    right.move((200, 150))
    gf.routing.route_astar(
        c, left.ports[1], right.ports[0], cross_section=cross_section
    )
    assert any(inst.cell.name.startswith(bend) for inst in c.insts)


@pytest.mark.parametrize(
    "bend",
    [
        pytest.param("bend_euler", id="bend_euler"),
        pytest.param("bend_circular", id="bend_circular"),
        pytest.param("bend_topic", id="bend_topic"),
        pytest.param(partial(gf.components.bend_euler, p=0.5), id="bend_euler_p0.5"),
    ],
)
def test_route_astar_connects_ports_and_avoids_obstacle(bend: ComponentSpec) -> None:
    """Regression test for issue #27 across all standard Manhattan bends."""
    distance = 2.0
    c = gf.Component()
    a = c << gf.components.straight(length=10)
    b = c << gf.components.straight(length=10)
    b.rotate(90)
    b.move((80, 80))
    ob = c << gf.components.rectangle(size=(20, 20), layer=(2, 0))
    ob.move((30, -10))

    route = gf.routing.route_astar(
        c,
        a.ports["o2"],
        b.ports["o1"],
        cross_section="strip",
        bend=bend,
        avoid_layers=[(2, 0)],
        distance=distance,
        resolution=1,
    )

    assert np.allclose(route.points[0], a.ports["o2"].center, atol=1e-6)
    assert np.allclose(route.points[-1], b.ports["o1"].center, atol=1e-6)
    assert c.stale_circuit_nets() == []

    merged = c.get_polygons(merge=True, by="tuple")
    wg_polys = merged.get((1, 0), [])
    ob_polys = merged.get((2, 0), [])
    assert len(wg_polys) == 1

    # Zero overlap with the obstacle polygon.
    c_wg = gf.Component()
    for poly in wg_polys:
        c_wg.add_polygon(poly, layer=(1, 0))
    c_ob = gf.Component()
    for poly in ob_polys:
        c_ob.add_polygon(poly, layer=(1, 0))
    overlap = gf.boolean(c_wg, c_ob, "and", layer=(1, 0))
    assert overlap.get_polygons(by="tuple").get((1, 0), []) == []

    # Every waveguide polygon vertex clears the (2, 0) obstacle box by at least `distance`.
    (ox0, oy0), (ox1, oy1) = ob.bbox
    pts = np.vstack(wg_polys)
    dx = np.maximum(0.0, np.maximum(ox0 - pts[:, 0], pts[:, 0] - ox1))
    dy = np.maximum(0.0, np.maximum(oy0 - pts[:, 1], pts[:, 1] - oy1))
    assert float(np.hypot(dx, dy).min()) >= distance - 1e-6


def test_route_astar_single_connects_to_ports() -> None:
    c = gf.Component()
    s1 = c << gf.components.straight(length=5)
    s2 = c << gf.components.straight(length=5)
    s2.move((30, 20))
    xs = np.linspace(-5, 40, 46)
    ys = np.linspace(-5, 30, 36)
    grid = np.zeros((len(xs), len(ys)), dtype=bool)
    route = route_astar_module.route_astar_single(
        c,
        s1.ports["o2"],
        s2.ports["o1"],
        resolution=1,
        blocked_grid=grid,
        x=xs,
        y=ys,
        start_node=(10, 5),
        end_node=(35, 25),
    )
    assert np.allclose(route.points[0], s1.ports["o2"].center, atol=1e-6)
    assert np.allclose(route.points[-1], s2.ports["o1"].center, atol=1e-6)
    assert len(c.get_polygons(merge=True, by="tuple").get((1, 0), [])) == 1
    assert c.stale_circuit_nets() == []
