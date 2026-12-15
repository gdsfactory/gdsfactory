"""gdsfactory9's `route_bundle` / `route_bundle_electrical` arguments gdsfactory10 now
honors: `steps`, `start_angles`/`end_angles`, `layer_label`,
`show_waypoints`/`layer_marker`, and the electrical bundle's `bboxes` and
`waypoints`; plus `get_min_spacing(sort_ports=)`."""

from __future__ import annotations

import warnings
from collections.abc import Iterator

import gdsfactory as gf
import numpy as np
import pytest
from gdsfactory._migration import GdsfDivergenceWarning
from gdsfactory.routing.route_bundle import get_min_spacing


@pytest.fixture(autouse=True)
def _divergence_is_an_error() -> Iterator[None]:
    with warnings.catch_warnings():
        warnings.simplefilter("error", GdsfDivergenceWarning)
        yield


def _mmis() -> tuple[gf.Component, list[gf.Port], list[gf.Port]]:
    c = gf.Component()
    a = c << gf.components.mmi1x2()
    b = c << gf.components.mmi1x2()
    b.move((200, 80))
    b.mirror()
    return c, [a.ports["o2"], a.ports["o3"]], [b.ports["o2"], b.ports["o3"]]


def _pads() -> tuple[gf.Component, list[gf.Port], list[gf.Port]]:
    c = gf.Component()
    p1 = c << gf.components.pad_array(columns=2)
    p2 = c << gf.components.pad_array(columns=2)
    p2.move((400, 400))
    return c, [p1.ports["e11"], p1.ports["e12"]], [p2.ports["e11"], p2.ports["e12"]]


def test_steps_lower_to_the_waypoints_gdsfactory_builds() -> None:
    c, ports1, ports2 = _mmis()
    by_steps = gf.routing.route_bundle(
        c, ports1, ports2, sort_ports=True, steps=[{"dx": 60}, {"dy": 80}]
    )
    x, y = ports1[0].center
    c2, ports1, ports2 = _mmis()
    by_waypoints = gf.routing.route_bundle(
        c2, ports1, ports2, sort_ports=True, waypoints=[(x + 60, y), (x + 60, y + 80)]
    )
    for a, b in zip(by_steps, by_waypoints):
        np.testing.assert_allclose(a, b)


def test_steps_and_waypoints_are_exclusive() -> None:
    c, ports1, ports2 = _mmis()
    with pytest.raises(ValueError, match="only one of steps or waypoints"):
        gf.routing.route_bundle(
            c, ports1, ports2, steps=[{"dx": 10}], waypoints=[(0, 0), (0, 10)]
        )


def test_a_step_with_an_unknown_directive_is_refused() -> None:
    c, ports1, ports2 = _mmis()
    with pytest.raises(ValueError, match="Invalid step directives"):
        gf.routing.route_bundle(c, ports1, ports2, steps=[{"dz": 10}])


def test_start_and_end_angles_override_the_port_orientation() -> None:
    c = gf.Component()
    s = c << gf.components.straight()
    t = c << gf.components.straight()
    t.move((100, 100))
    (route,) = gf.routing.route_bundle(
        c, [s.ports["o2"]], [t.ports["o1"]], start_angles=90, end_angles=270
    )
    # It leaves upwards and arrives from below, not east then west.
    points = route.points
    assert points[1][0] == pytest.approx(points[0][0])
    assert points[1][1] > points[0][1]
    assert points[-2][0] == pytest.approx(points[-1][0])
    assert points[-2][1] < points[-1][1]


def test_angles_need_one_value_per_port() -> None:
    c, ports1, ports2 = _mmis()
    with pytest.raises(ValueError, match="start_angles has 3 values for 2 ports"):
        gf.routing.route_bundle(c, ports1, ports2, start_angles=[0, 0, 0])


@pytest.mark.parametrize("electrical", [False, True])
def test_layer_label_marks_each_route_with_its_length(electrical: bool) -> None:
    if electrical:
        c, ports1, ports2 = _pads()
        routes = gf.routing.route_bundle_electrical(
            c, ports1, ports2, width=10, layer=(49, 0), layer_label=(10, 0)
        )
    else:
        c, ports1, ports2 = _mmis()
        routes = gf.routing.route_bundle(
            c, ports1, ports2, sort_ports=True, layer_label=(10, 0)
        )
    # gdsfactory's text: the length in µm, three decimals.
    texts = sorted(label[0] for label in c.labels())
    assert texts == sorted(f"{route.route_length * 0.001:.3f}" for route in routes)


@pytest.mark.parametrize("electrical", [False, True])
def test_layer_marker_places_a_square_per_waypoint(electrical: bool) -> None:
    if electrical:
        c, ports1, ports2 = _pads()
        before = len(c.insts)
        gf.routing.route_bundle_electrical(
            c,
            ports1,
            ports2,
            width=10,
            layer=(49, 0),
            waypoints=[(75, 200), (475, 200)],
            show_waypoints=True,
            layer_marker=(2, 0),
        )
        markers = len(c.insts) - before
    else:
        c, ports1, ports2 = _mmis()
        gf.routing.route_bundle(
            c,
            ports1,
            ports2,
            sort_ports=True,
            steps=[{"dx": 60}, {"dy": 80}],
            layer_marker=(2, 0),
        )
        markers = sum(1 for inst in c.insts if "rectangle" in inst.cell.name)
    assert markers == 2


def test_show_waypoints_needs_a_marker_layer() -> None:
    c, ports1, ports2 = _mmis()
    with pytest.raises(ValueError, match="needs layer_marker"):
        gf.routing.route_bundle(
            c, ports1, ports2, steps=[{"dx": 60}, {"dy": 80}], show_waypoints=True
        )


@pytest.mark.parametrize("electrical", [False, True])
def test_bboxes_reach_the_planner_in_dbu(
    monkeypatch: pytest.MonkeyPatch, electrical: bool
) -> None:
    import importlib

    module = importlib.import_module("gdsfactory.routing.route_bundle")

    from unittest.mock import Mock

    spy = Mock(wraps=module.route_smart)
    monkeypatch.setattr(module, "route_smart", spy)
    if electrical:
        c, ports1, ports2 = _pads()
        gf.routing.route_bundle_electrical(
            c, ports1, ports2, width=10, layer=(49, 0), bboxes=[(-50, 150, 300, 250)]
        )
    else:
        c, ports1, ports2 = _mmis()
        gf.routing.route_bundle(c, ports1, ports2, bboxes=[(-50, 150, 300, 250)])
    (box,) = [box for call in spy.call_args_list for box in call.kwargs["bboxes"]]
    assert (box.x0, box.y0, box.x1, box.y1) == (-50_000, 150_000, 300_000, 250_000)


def test_bboxes_accept_a_component_bbox() -> None:
    c, ports1, ports2 = _pads()
    obstacle = c << gf.components.rectangle(size=(350, 100), layer=(49, 0))
    obstacle.move((-50, 150))
    gf.routing.route_bundle_electrical(
        c, ports1[:1], ports2[:1], width=10, layer=(49, 0), bboxes=[obstacle.bbox()]
    )


def test_electrical_waypoints_run_each_wire_in_its_own_lane() -> None:
    c, ports1, ports2 = _pads()
    routes = gf.routing.route_bundle_electrical(
        c,
        ports1,
        ports2,
        width=10,
        layer=(49, 0),
        separation=5,
        waypoints=[(75, 200), (475, 200)],
    )
    # Each wire's longest horizontal leg is its lane.
    lanes = sorted(
        max(
            (
                (abs(x1 - x0), float(y0))
                for (x0, y0), (x1, y1) in zip(route.points[:-1], route.points[1:])
                if y0 == y1
            ),
        )[1]
        for route in routes
    )
    # Two horizontal lanes, a wire width plus separation apart, round y=200.
    assert lanes == pytest.approx([192.5, 207.5])


def test_get_min_spacing_sort_ports() -> None:
    ports1 = [
        gf.Port(f"a{i}", center=(0, y), width=0.5, orientation=0, layer=(1, 0))
        for i, y in enumerate((0, 10, 20))
    ]
    ports2 = [
        gf.Port(f"b{i}", center=(100, y), width=0.5, orientation=180, layer=(1, 0))
        for i, y in enumerate((-5, 25, 15))
    ]
    # Sorted, the pairs step -1, +1, +1 (a span of two pitches); as given,
    # -1, +1, -1 (one pitch).
    assert get_min_spacing(ports1, ports2) == pytest.approx(2 * 5.0 + 2 * 5.0 + 1.0)
    assert get_min_spacing(ports1, ports2, sort_ports=False) == pytest.approx(
        1 * 5.0 + 2 * 5.0 + 1.0
    )
