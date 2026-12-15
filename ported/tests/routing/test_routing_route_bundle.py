from __future__ import annotations

import numpy as np
import pytest

A_METAL_PROFILE_HAS_NO_BEND = (
    "gdsfactory10's `CrossSection`/`Port` carry no electrical kind, so a "
    "metal or multi-section profile's ports are `optical` and the route "
    "defaults to `bend_euler`; gdsfactory picks the profile's bend "
    "(`wire_corner`/`wire_corner_sections`) — a profile-model re-model"
)
from pytest_regressions.data_regression import DataRegressionFixture

import gdsfactory as gf
from gdsfactory import Port
from gdsfactory.component import Component
from gdsfactory.difftest import difftest
from gdsfactory.routing.route_bundle import route_bundle
from gdsfactory.typings import AngleInDegrees, Delta


@pytest.mark.accepted_divergence(
    "gdsfactory10's `Route.length` sums the placed cells' recorded lengths, "
    "while gdsfactory's `ManhattanRoute.length` carries the exact spine "
    "lengths (sub-dbu): the two differ by <1 dbu per route (a routing "
    "precision divergence)"
)
def test_route_bundle(
    data_regression: DataRegressionFixture, check: bool = True
) -> None:
    if check:
        pitch = 127.0
        xs_top = [-100, -90, -80, 0, 10, 20, 40, 50, 80, 90, 100, 105, 110, 115]
        N = len(xs_top)
        xs_bottom = [(i - N / 2) * pitch for i in range(N)]
        layer = 1

        top_ports = [
            Port(
                name=f"top_{i}",
                center=(xs_top[i], 0),
                cross_section=gf.cross_section.strip(width=0.5, layer=layer),
                orientation=270,
            )
            for i in range(N)
        ]

        bot_ports = [
            Port(
                name=f"bot_{i}",
                center=(xs_bottom[i], -400),
                cross_section=gf.cross_section.strip(width=0.5, layer=layer),
                orientation=90,
            )
            for i in range(N)
        ]

        c = gf.Component(name="test_route_bundle")
        routes = route_bundle(
            c,
            top_ports,
            bot_ports,
            start_straight_length=5,
            end_straight_length=10,
            cross_section="strip",
        )
        lengths = {i: route.length for i, route in enumerate(routes)}
        if data_regression:
            data_regression.check(lengths)
            difftest(c)


@pytest.mark.parametrize("config", ["A", "C"])
@pytest.mark.accepted_divergence(
    "gdsfactory10's `Route.length` sums the placed cells' recorded lengths, "
    "while gdsfactory's `ManhattanRoute.length` carries the exact spine "
    "lengths (sub-dbu): the two differ by <1 dbu per route (a routing "
    "precision divergence)"
)
def test_connect_corner(
    config: str, data_regression: DataRegressionFixture, check: bool = True, n: int = 6
) -> None:
    d = 10.0
    sep = 5.0
    layer = 1
    c = Component(name=f"test_connect_corner_{config}")

    if config in {"A", "B"}:
        a = 100.0
        ports_A_TR = [
            Port(
                name=f"A_TR_{i}",
                center=(d, a / 2 + i * sep),
                cross_section=gf.cross_section.strip(width=0.5, layer=layer),
                orientation=0,
            )
            for i in range(n)
        ]

        ports_A_TL = [
            Port(
                name=f"A_TL_{i}",
                center=(-d, a / 2 + i * sep),
                cross_section=gf.cross_section.strip(width=0.5, layer=layer),
                orientation=180,
            )
            for i in range(n)
        ]

        ports_A_BR = [
            Port(
                name=f"A_BR_{i}",
                center=(d, -a / 2 - i * sep),
                cross_section=gf.cross_section.strip(width=0.5, layer=layer),
                orientation=0,
            )
            for i in range(n)
        ]

        ports_A_BL = [
            Port(
                name=f"A_BL_{i}",
                center=(-d, -a / 2 - i * sep),
                cross_section=gf.cross_section.strip(width=0.5, layer=layer),
                orientation=180,
            )
            for i in range(n)
        ]

        ports_A = [ports_A_TR, ports_A_TL, ports_A_BR, ports_A_BL]

        ports_B_TR = [
            Port(
                name=f"B_TR_{i}",
                center=(a / 2 + i * sep, d),
                cross_section=gf.cross_section.strip(width=0.5, layer=layer),
                orientation=90,
            )
            for i in range(n)
        ]

        ports_B_TL = [
            Port(
                name=f"B_TL_{i}",
                center=(-a / 2 - i * sep, d),
                cross_section=gf.cross_section.strip(width=0.5, layer=layer),
                orientation=90,
            )
            for i in range(n)
        ]

        ports_B_BR = [
            Port(
                name=f"B_BR_{i}",
                center=(a / 2 + i * sep, -d),
                cross_section=gf.cross_section.strip(width=0.5, layer=layer),
                orientation=270,
            )
            for i in range(n)
        ]

        ports_B_BL = [
            Port(
                name=f"B_BL_{i}",
                center=(-a / 2 - i * sep, -d),
                cross_section=gf.cross_section.strip(width=0.5, layer=layer),
                orientation=270,
            )
            for i in range(n)
        ]

        ports_B = [ports_B_TR, ports_B_TL, ports_B_BR, ports_B_BL]

    elif config in {"C", "D"}:
        a = n * sep + 2 * d
        ports_A_TR = [
            Port(
                name=f"A_TR_{i}",
                center=(a, d + i * sep),
                cross_section=gf.cross_section.strip(width=0.5, layer=layer),
                orientation=0,
            )
            for i in range(n)
        ]

        ports_A_TL = [
            Port(
                name=f"A_TL_{i}",
                center=(-a, d + i * sep),
                cross_section=gf.cross_section.strip(width=0.5, layer=layer),
                orientation=180,
            )
            for i in range(n)
        ]

        ports_A_BR = [
            Port(
                name=f"A_BR_{i}",
                center=(a, -d - i * sep),
                cross_section=gf.cross_section.strip(width=0.5, layer=layer),
                orientation=0,
            )
            for i in range(n)
        ]

        ports_A_BL = [
            Port(
                name=f"A_BL_{i}",
                center=(-a, -d - i * sep),
                cross_section=gf.cross_section.strip(width=0.5, layer=layer),
                orientation=180,
            )
            for i in range(n)
        ]

        ports_A = [ports_A_TR, ports_A_TL, ports_A_BR, ports_A_BL]

        ports_B_TR = [
            Port(
                name=f"B_TR_{i}",
                center=(d + i * sep, a),
                cross_section=gf.cross_section.strip(width=0.5, layer=layer),
                orientation=90,
            )
            for i in range(n)
        ]

        ports_B_TL = [
            Port(
                name=f"B_TL_{i}",
                center=(-d - i * sep, a),
                cross_section=gf.cross_section.strip(width=0.5, layer=layer),
                orientation=90,
            )
            for i in range(n)
        ]

        ports_B_BR = [
            Port(
                name=f"B_BR_{i}",
                center=(d + i * sep, -a),
                cross_section=gf.cross_section.strip(width=0.5, layer=layer),
                orientation=270,
            )
            for i in range(n)
        ]

        ports_B_BL = [
            Port(
                name=f"B_BL_{i}",
                center=(-d - i * sep, -a),
                cross_section=gf.cross_section.strip(width=0.5, layer=layer),
                orientation=270,
            )
            for i in range(n)
        ]

        ports_B = [ports_B_TR, ports_B_TL, ports_B_BR, ports_B_BL]

    lengths = {}
    i = 0
    for ports1, ports2 in zip(ports_A, ports_B, strict=False):
        if config in {"A", "C"}:
            routes = route_bundle(c, ports1, ports2, cross_section="strip")
            for route in routes:
                lengths[i] = route.length
                i += 1

        elif config in {"B", "D"}:
            routes = route_bundle(c, ports2, ports1, cross_section="strip")
            for route in routes:
                lengths[i] = route.length
                i += 1

    if check:
        data_regression.check(lengths)
        difftest(c)


@pytest.mark.accepted_divergence(
    "gdsfactory10's `Route.length` sums the placed cells' recorded lengths, "
    "while gdsfactory's `ManhattanRoute.length` carries the exact spine "
    "lengths (sub-dbu): the two differ by <1 dbu per route (a routing "
    "precision divergence)"
)
def test_route_bundle_udirect(
    data_regression: DataRegressionFixture,
    check: bool = True,
    dy: Delta = 200,
    angle: float = 270,
) -> None:
    xs1 = [-100, -90, -80, -55, -35, 24, 0] + [200, 210, 240]
    axis = "X" if angle in {0, 180} else "Y"

    pitch = 10.0
    N = len(xs1)
    xs2 = [70 + i * pitch for i in range(N)]
    layer = 1

    if axis == "X":
        ports1 = [
            Port(
                name=f"top_{i}",
                center=(0, xs1[i]),
                cross_section=gf.cross_section.strip(width=0.5, layer=layer),
                orientation=angle,
            )
            for i in range(N)
        ]
        ports2 = [
            Port(
                name=f"bot_{i}",
                center=(dy, xs2[i]),
                cross_section=gf.cross_section.strip(width=0.5, layer=layer),
                orientation=angle,
            )
            for i in range(N)
        ]

    else:
        ports1 = [
            Port(
                name=f"top_{i}",
                center=(xs1[i], 0),
                cross_section=gf.cross_section.strip(width=0.5, layer=layer),
                orientation=angle,
            )
            for i in range(N)
        ]
        ports2 = [
            Port(
                name=f"bot_{i}",
                center=(xs2[i], dy),
                cross_section=gf.cross_section.strip(width=0.5, layer=layer),
                orientation=angle,
            )
            for i in range(N)
        ]

    c = gf.Component(name="test_route_bundle_udirect")
    routes = route_bundle(
        c,
        ports1,
        ports2,
        bend=gf.components.bend_circular,
        end_straight_length=30,
        sort_ports=True,
        cross_section="strip",
    )
    lengths = {i: route.length for i, route in enumerate(routes)}

    if check:
        data_regression.check(lengths)
        difftest(c)


@pytest.mark.parametrize("angle", [0, 90, 180, 270])
@pytest.mark.accepted_divergence(
    "gdsfactory10's `Route.length` sums the placed cells' recorded lengths, "
    "while gdsfactory's `ManhattanRoute.length` carries the exact spine "
    "lengths (sub-dbu): the two differ by <1 dbu per route (a routing "
    "precision divergence)"
)
def test_route_bundle_u_indirect(
    data_regression: DataRegressionFixture,
    angle: AngleInDegrees,
    check: bool = True,
    dy: Delta = -200,
) -> None:
    xs1 = [-100, -90, -80, -55, -35] + [200, 210, 240]

    axis = "X" if angle in {0, 180} else "Y"

    layer = 1
    pitch = 10.0
    N = len(xs1)
    xs2 = [50 + i * pitch for i in range(N)]

    a1 = angle
    a2 = a1 + 180

    if axis == "X":
        ports1 = [
            Port(
                name=f"top_{i}",
                center=(0, xs1[i]),
                cross_section=gf.cross_section.strip(width=0.5, layer=layer),
                orientation=a1,
            )
            for i in range(N)
        ]
        ports2 = [
            Port(
                name=f"bot_{i}",
                center=(dy, xs2[i]),
                cross_section=gf.cross_section.strip(width=0.5, layer=layer),
                orientation=a2,
            )
            for i in range(N)
        ]

    else:
        ports1 = [
            Port(
                name=f"top_{i}",
                center=(xs1[i], 0),
                cross_section=gf.cross_section.strip(width=0.5, layer=layer),
                orientation=a1,
            )
            for i in range(N)
        ]
        ports2 = [
            Port(
                name=f"bot_{i}",
                center=(xs2[i], dy),
                cross_section=gf.cross_section.strip(width=0.5, layer=layer),
                orientation=a2,
            )
            for i in range(N)
        ]

    c = gf.Component(name=f"test_route_bundle_u_indirect_{angle}_{dy}")

    routes = route_bundle(
        c,
        ports1,
        ports2,
        bend=gf.components.bend_circular,
        end_straight_length=15,
        start_straight_length=5,
        radius=5,
        cross_section="strip",
    )
    lengths = {i: route.length for i, route in enumerate(routes)}
    if check:
        data_regression.check(lengths)
        difftest(c)


@pytest.mark.accepted_divergence(
    "gdsfactory10's `Route.length` sums the placed cells' recorded lengths, "
    "while gdsfactory's `ManhattanRoute.length` carries the exact spine "
    "lengths (sub-dbu): the two differ by <1 dbu per route (a routing "
    "precision divergence)"
)
def test_facing_ports(
    data_regression: DataRegressionFixture,
    check: bool = True,
) -> None:
    xs1 = [-500, -300, -100, -90, -80, -55, -35, 200, 210, 240, 500, 650]

    pitch = 10.0
    N = len(xs1)
    xs2 = [-20 + i * pitch for i in range(N // 2)]
    xs2 += [400 + i * pitch for i in range(N // 2)]

    a1 = 90
    a2 = a1 + 180
    layer = 1

    ports1 = [
        Port(
            name=f"top_{i}",
            center=(xs1[i], +0),
            cross_section=gf.cross_section.strip(width=0.5, layer=layer),
            orientation=a1,
        )
        for i in range(N)
    ]
    ports2 = [
        Port(
            name=f"bot_{i}",
            center=(xs2[i], 200),
            cross_section=gf.cross_section.strip(width=0.5, layer=layer),
            orientation=a2,
        )
        for i in range(N)
    ]

    c = gf.Component(name="test_facing_ports")
    routes = route_bundle(c, ports1, ports2, cross_section="strip")

    lengths = {i: route.length for i, route in enumerate(routes)}
    if check:
        data_regression.check(lengths)
        difftest(c)


@pytest.mark.accepted_divergence(
    "`Route.length` is the routed `gf.Spine`'s polyline length in microns (gdsfactory10"
    " routes return a Spine, `specs/gdsf-python.md`); gdsfactory's route length"
    " is `Route.route_length`, which reads gdsfactory's 107774.356 dbu here "
    "(`.length` reads 114.5)"
)
def test_route_bundle_small() -> None:
    c = gf.Component()
    c1 = c << gf.components.mmi2x2()
    c2 = c << gf.components.mmi2x2()
    c2.dmove((100, 40))
    routes = route_bundle(
        c,
        [c1.ports["o3"], c1.ports["o4"]],
        [c2.ports["o2"], c2.ports["o1"]],
        separation=5.0,
        cross_section="strip",
        sort_ports=True,
    )

    expected_length = 107774.356

    for route in routes:
        assert np.isclose(route.length, expected_length), route.length


@pytest.mark.accepted_divergence(
    "gdsfactory10's `Route.length` sums the placed cells' recorded lengths, "
    "while gdsfactory's `ManhattanRoute.length` carries the exact spine "
    "lengths (sub-dbu): the two differ by <1 dbu per route (a routing "
    "precision divergence)"
)
def test_route_bundle_width() -> None:
    top = gf.Component()
    wg1 = top << gf.components.straight()
    wg2 = top << gf.components.straight()
    wg2.movey(50)
    wg3 = top << gf.components.straight()
    wg3.move((50, 20))
    wg4 = top << gf.components.straight()
    wg4.move((50, 70))

    route = gf.routing.route_bundle(
        top,
        [wg1["o2"], wg2["o2"]],
        [wg3["o1"], wg4["o1"]],
        layer=(1, 0),
        route_width=0.5,
    )
    expected_length = 53274.356
    assert route[0].length == expected_length, route[0].length


@pytest.mark.accepted_divergence(
    "`Route.length` is the routed `gf.Spine`'s polyline length in microns (gdsfactory10"
    " routes return a Spine, `specs/gdsf-python.md`); gdsfactory's route length"
    " is `Route.route_length`, and the `layer_label` text carries it in µm: "
    "107.774 on both routes, as gdsfactory"
)
def test_route_bundle_layer_label_in_um() -> None:
    c = gf.Component()
    c1 = c << gf.components.mmi2x2()
    c2 = c << gf.components.mmi2x2()
    c2.dmove((100, 40))
    routes = route_bundle(
        c,
        [c1.ports["o3"], c1.ports["o4"]],
        [c2.ports["o2"], c2.ports["o1"]],
        separation=5.0,
        cross_section="strip",
        sort_ports=True,
        layer_label="TEXT",
    )

    labels = sorted(float(t.string) for t in c.get_labels("TEXT", recursive=False))
    lengths_um = sorted(route.length * c.kcl.dbu for route in routes)
    assert np.allclose(labels, lengths_um), labels
