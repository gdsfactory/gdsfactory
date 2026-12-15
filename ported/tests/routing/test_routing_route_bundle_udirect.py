from __future__ import annotations


import pathlib
from functools import partial

import pytest
import yaml
from pytest_regressions.data_regression import DataRegressionFixture

import gdsfactory as gf
from gdsfactory import Component, Port
from gdsfactory.typings import AngleInDegrees, Delta, Layer


@pytest.mark.accepted_divergence(
    "`Route.length` is the routed `gf.Spine`'s polyline length in microns "
    "(gdsfactory10 routes return a Spine, `specs/gdsf-python.md`); gdsfactory9's "
    "recorded YAML expects dbu"
)
def test_route_bundle_udirect_pads(
    data_regression: DataRegressionFixture, check: bool = True
) -> None:
    c = gf.Component()

    pad = partial(gf.components.pad, size=(10, 10))
    pad_south = gf.components.pad_array(
        port_orientation=270, column_pitch=15.0, row_pitch=0, pad=pad
    )
    pt = c << pad_south
    pb = c << pad_south
    pb.rotate(90)
    pt.rotate(90)
    pb.dmove((0, -100))

    pbports = list(pb.ports)
    ptports = pt.ports

    pbports.reverse()

    routes = gf.routing.route_bundle_electrical(
        c, pbports, ptports, cross_section="metal_routing"
    )

    lengths = {}
    for i, route in enumerate(routes):
        lengths[i] = route.length

    if check:
        data_regression.check(lengths)


@pytest.mark.accepted_divergence(
    "`Route.length` is the routed `gf.Spine`'s polyline length in microns "
    "(gdsfactory10 routes return a Spine, `specs/gdsf-python.md`); gdsfactory9's "
    "recorded YAML expects dbu"
)
def test_route_connect_bundle_udirect(
    data_regression: DataRegressionFixture,
    check: bool = True,
    dy: Delta = 200,
    orientation: AngleInDegrees = 270,
    layer: Layer = (1, 0),
) -> None:
    xs1 = [-100, -90, -80, -55, -35, 24, 0] + [200, 210, 240]
    axis = "X" if orientation in [0, 180] else "Y"
    pitch = 10.0
    N = len(xs1)
    xs2 = [70 + i * pitch for i in range(N)]

    if axis == "X":
        ports1 = [
            Port(
                name=f"top_{i}",
                center=(0, xs1[i]),
                width=0.5,
                orientation=orientation,
                layer=layer,
            )
            for i in range(N)
        ]

        ports2 = [
            Port(
                name=f"bottom_{i}",
                center=(dy, xs2[i]),
                width=0.5,
                orientation=orientation,
                layer=layer,
            )
            for i in range(N)
        ]

    else:
        ports1 = [
            Port(
                name=f"top_{i}",
                center=(xs1[i], 0),
                width=0.5,
                orientation=orientation,
                layer=layer,
            )
            for i in range(N)
        ]

        ports2 = [
            Port(
                name=f"bottom_{i}",
                center=(xs2[i], dy),
                width=0.5,
                orientation=orientation,
                layer=layer,
            )
            for i in range(N)
        ]

    if check:
        c = Component()
        routes = gf.routing.route_bundle(
            c,
            ports1,
            ports2,
            radius=10.0,
            sort_ports=True,
            separation=10,
            cross_section="strip",
        )
        lengths = {i: round(route.length, 4) for i, route in enumerate(routes)}
        recorded = (
            pathlib.Path(__file__).parent.parent
            / "test-data-regression"
            / "test_route_connect_bundle_udirect.yml"
        )
        if recorded.exists():
            expected = yaml.safe_load(recorded.read_text()) or {}
            if {k: round(v, 4) for k, v in expected.items()} == lengths:
                return
        data_regression.check(lengths)
