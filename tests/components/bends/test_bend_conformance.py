"""Bend conformance: every bend in every place a bend is used.

Each bend runs through routers, spirals, couplers, rings and bend chains. Every
result must:

- build without errors or routing warnings;
- draw the expected number of waveguide polygons, without cracks (no space
  below 5 nm between polygons);
- keep the same polygons, without cracks, when placed at an off-grid angle;
- keep the drawn spacing that the cell or router promises, where it promises one;
- for fixed-length cells, have the requested length.

Add new bends to ``MANHATTAN_BENDS`` or ``ALL_ANGLE_BENDS``, or to ``NOT_BENDS``
with the reason. ``test_every_bend_is_classified`` fails for unclassified cells.
Known failures are listed in ``KNOWN_FAILURES`` with their issue and are strict
xfails, so they show up as soon as they are fixed.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import Any

import kfactory as kf
import pytest

import gdsfactory as gf
from gdsfactory.typings import ComponentSpec

WG = (1, 0)
CRACK = 5  # dbu, smaller spaces between polygons are cracks
TOLERANCE = 2  # dbu, grid rounding of off-grid shapes

MANHATTAN_BENDS: dict[str, ComponentSpec] = {
    "bend_euler": "bend_euler",
    "bend_euler_p0.5": partial(gf.components.bend_euler, p=0.5),
    "bend_circular": "bend_circular",
    "bend_modified_hermite": "bend_modified_hermite",
    "bend_topic": "bend_topic",
    "bend_circular_radial_offset": partial(
        gf.components.bend_circular, radial_offset=0.05
    ),
}
ALL_ANGLE_BENDS: dict[str, ComponentSpec] = {
    "bend_euler_all_angle": "bend_euler_all_angle",
    "bend_circular_all_angle": "bend_circular_all_angle",
    "bend_modified_hermite_all_angle": "bend_modified_hermite_all_angle",
    "bend_topic_all_angle": "bend_topic_all_angle",
    "bend_circular_all_angle_radial_offset": partial(
        gf.components.bend_circular_all_angle, radial_offset=0.05
    ),
}
NOT_BENDS = {
    # 180 degree versions of the bends above
    "bend_circular180": "180 degree alias of bend_circular",
    "bend_euler180": "180 degree alias of bend_euler",
    "bend_modified_hermite180": "180 degree alias of bend_modified_hermite",
    "bend_topic180": "180 degree alias of bend_topic",
    # s-bends: no angle, routers use them as sbend
    "bend_s": "s-bend",
    "bend_s_offset": "s-bend",
    "bend_euler_s": "s-bend",
    "bend_modified_hermite_s": "s-bend",
    "bend_topic_s": "s-bend",
    "bend_s_mode_converter": "s-bend mode converter",
    # bends with extra structures or ports
    "bend_circular_heater": "heater bend with electrical ports",
}


@dataclass
class Result:
    component: gf.Component
    polygons: int | None  # expected waveguide polygons, None: don't check
    spacing: float | None = None  # promised drawn spacing in um, None: none
    length: tuple[float, float] | None = None  # (requested, drawn) length in um


def _two_straights(
    c: gf.Component, dx: float, dy: float, rotation: float = 90, **kwargs: Any
) -> tuple[gf.ComponentReference, gf.ComponentReference]:
    a = c << gf.components.straight(length=10, **kwargs)
    b = c << gf.components.straight(length=10, **kwargs)
    b.rotate(rotation)
    b.move((dx, dy))
    return a, b


def _bundle_ports(c: gf.Component) -> tuple[list[gf.Port], list[gf.Port]]:
    for i in range(4):
        a = c << gf.components.straight(length=10)
        a.move((0, 20 * i))
        b = c << gf.components.straight(length=10)
        b.move((300, 150 + 20 * i))
        c.add_port(f"a{i}", port=a.ports["o2"])
        c.add_port(f"b{i}", port=b.ports["o1"])
    return [c.ports[f"a{i}"] for i in range(4)], [c.ports[f"b{i}"] for i in range(4)]


def route_l(bend: ComponentSpec) -> Result:
    c = gf.Component()
    a, b = _two_straights(c, 100, 100)
    gf.routing.route_single(
        c, a.ports["o2"], b.ports["o1"], bend=bend, cross_section="strip"
    )
    return Result(c, 1)


def route_z(bend: ComponentSpec) -> Result:
    c = gf.Component()
    a, b = _two_straights(c, 100, 50, rotation=0)
    gf.routing.route_single(
        c, a.ports["o2"], b.ports["o1"], bend=bend, cross_section="strip"
    )
    return Result(c, 1)


def route_u(bend: ComponentSpec) -> Result:
    c = gf.Component()
    a, b = _two_straights(c, 0, 60, rotation=180)
    gf.routing.route_single(
        c, a.ports["o2"], b.ports["o2"], bend=bend, cross_section="strip"
    )
    return Result(c, 1)


def route_steps(bend: ComponentSpec) -> Result:
    c = gf.Component()
    a, b = _two_straights(c, 200, 120, rotation=0)
    gf.routing.route_single(
        c,
        a.ports["o2"],
        b.ports["o1"],
        bend=bend,
        cross_section="strip",
        steps=[{"dx": 60}, {"dy": 60}, {"dx": 60}, {"dy": 60}],
    )
    return Result(c, 1)


def route_auto_taper(bend: ComponentSpec) -> Result:
    c = gf.Component()
    a, b = _two_straights(c, 100, 100, width=1.0)
    gf.routing.route_single(
        c,
        a.ports["o2"],
        b.ports["o1"],
        bend=bend,
        cross_section="strip",
        auto_taper=True,
        allow_width_mismatch=True,
    )
    return Result(c, 1)


def route_bundle(bend: ComponentSpec) -> Result:
    c = gf.Component()
    ports1, ports2 = _bundle_ports(c)
    gf.routing.route_bundle(
        c, ports1, ports2, bend=bend, cross_section="strip", separation=3
    )
    return Result(c, 4, spacing=3)


def route_bundle_waypoints(bend: ComponentSpec) -> Result:
    c = gf.Component()
    ports1, ports2 = _bundle_ports(c)
    gf.routing.route_bundle(
        c,
        ports1,
        ports2,
        bend=bend,
        cross_section="strip",
        separation=3,
        waypoints=[(100, 30), (100, 250), (200, 250)],
    )
    return Result(c, 4, spacing=3)


def route_bundle_start_end(bend: ComponentSpec) -> Result:
    c = gf.Component()
    ports1, ports2 = _bundle_ports(c)
    gf.routing.route_bundle(
        c,
        ports1,
        ports2,
        bend=bend,
        cross_section="strip",
        separation=3,
        start_straight_length=20,
        end_straight_length=20,
    )
    return Result(c, 4, spacing=3)


def route_south(bend: ComponentSpec) -> Result:
    c = gf.Component()
    mmi = c << gf.components.mmi2x2()
    gf.routing.route_south(c, mmi, bend=bend, cross_section="strip")
    return Result(c, 1)


def route_ports_to_side(bend: ComponentSpec) -> Result:
    c = gf.Component()
    mmi = c << gf.components.mmi2x2()
    gf.routing.route_ports_to_side(
        c, ports=mmi.ports, side="south", cross_section="strip", bend=bend
    )
    return Result(c, 1)


def route_astar(bend: ComponentSpec) -> Result:
    c = gf.Component()
    a, b = _two_straights(c, 80, 80)
    obstacle = c << gf.components.rectangle(size=(20, 20), layer=(2, 0))
    obstacle.move((30, -10))
    gf.routing.route_astar(
        c,
        a.ports["o2"],
        b.ports["o1"],
        cross_section="strip",
        bend=bend,
        avoid_layers=[(2, 0)],
        distance=2,
        resolution=1,
    )
    return Result(c, 1)


def add_fiber_array(bend: ComponentSpec) -> Result:
    c = gf.routing.add_fiber_array(
        gf.components.mmi2x2(), bend=bend, cross_section="strip"
    )
    return Result(c, None)


def spiral(bend: ComponentSpec) -> Result:
    # spacing is center to center
    return Result(gf.components.spiral(bend=bend, spacing=3), 1, spacing=2.5)


def spiral_double(bend: ComponentSpec) -> Result:
    # separation is center to center
    return Result(gf.components.spiral_double(bend=bend, separation=2), 1, spacing=1.5)


def spiral_racetrack(bend: ComponentSpec) -> Result:
    # the smallest spacing is 2 um, center to center
    return Result(gf.components.spiral_racetrack(bend=bend), 1, spacing=1.5)


def spiral_racetrack_fixed_length(bend: ComponentSpec) -> Result:
    c = gf.components.spiral_racetrack_fixed_length(bend=bend, length=1000)
    return Result(c, 1, length=(1000, c.info["length"]))


def spiral_racetrack_heater_metal(bend: ComponentSpec) -> Result:
    c = gf.components.spiral_racetrack_heater_metal(bend=bend, spacing=2)
    return Result(c, 1, spacing=1.5)


def coupler90(bend: ComponentSpec) -> Result:
    return Result(gf.components.coupler90(bend=bend, gap=0.2), 2, spacing=0.2)


def ring_crow(bend: ComponentSpec) -> Result:
    return Result(gf.components.ring_crow(bends=(bend,) * 3), 5, spacing=0.2)


def cutback_bend90(bend: ComponentSpec) -> Result:
    return Result(gf.components.cutback_bend90(component=bend), 1)


def bend_chain(bend: ComponentSpec) -> Result:
    """Bends connected to each other, turning both ways."""
    c = gf.Component()
    previous = c << gf.components.straight(length=5)
    for k in range(6):
        b = c << gf.get_component(bend)
        b.connect("o1", previous.ports["o2"], mirror=bool(k % 2))
        previous = b
    return Result(c, 1)


def route_bundle_all_angle(bend: ComponentSpec) -> Result:
    c = gf.Component()
    for i in range(3):
        a = c << gf.components.straight(length=10)
        a.move((0, 10 * i))
        b = c << gf.components.straight(length=10)
        b.dmove((150, 60 + 10 * i))
        b.rotate(30)
        c.add_port(f"a{i}", port=a.ports["o2"])
        c.add_port(f"b{i}", port=b.ports["o1"])
    gf.routing.route_bundle_all_angle(
        c,
        [c.ports[f"a{i}"] for i in range(3)],
        [c.ports[f"b{i}"] for i in range(3)],
        bend=bend,
        cross_section="strip",
    )
    return Result(c, 3)


def coupler_bend(bend: ComponentSpec) -> Result:
    return Result(gf.components.coupler_bend(bend=bend), 2, spacing=0.2)


def ring_single_bend_coupler(bend: ComponentSpec) -> Result:
    return Result(
        gf.components.ring_single_bend_coupler(bend_all_angle=bend), 2, spacing=0.2
    )


def ring_double_bend_coupler(bend: ComponentSpec) -> Result:
    return Result(gf.components.ring_double_bend_coupler(bend=bend), 3, spacing=0.2)


MANHATTAN_USES: list[Callable[[ComponentSpec], Result]] = [
    route_l,
    route_z,
    route_u,
    route_steps,
    route_auto_taper,
    route_bundle,
    route_bundle_waypoints,
    route_bundle_start_end,
    route_south,
    route_ports_to_side,
    route_astar,
    add_fiber_array,
    spiral,
    spiral_double,
    spiral_racetrack,
    spiral_racetrack_fixed_length,
    spiral_racetrack_heater_metal,
    coupler90,
    ring_crow,
    cutback_bend90,
    bend_chain,
]
ALL_ANGLE_USES: list[Callable[[ComponentSpec], Result]] = [
    route_bundle_all_angle,
    coupler_bend,
    ring_single_bend_coupler,
    ring_double_bend_coupler,
]

HERMITE = "https://github.com/gdsfactory/gdsfactory/issues/4982"
SPIRAL_DOUBLE = "https://github.com/gdsfactory/gdsfactory/issues/4983"
COUPLER_BEND = "https://github.com/gdsfactory/gdsfactory/issues/4984"

KNOWN_FAILURES: dict[tuple[str, str], str] = {
    **{
        ("bend_modified_hermite", use.__name__): HERMITE
        for use in MANHATTAN_USES
        if use not in (spiral, spiral_double, cutback_bend90, bend_chain)
    },
    **{
        ("bend_modified_hermite_all_angle", use.__name__): HERMITE
        for use in ALL_ANGLE_USES
    },
    **{(bend, "spiral_double"): SPIRAL_DOUBLE for bend in MANHATTAN_BENDS},
    **{
        (bend, use): COUPLER_BEND
        for bend in ("bend_euler_all_angle", "bend_topic_all_angle")
        for use in ("coupler_bend", "ring_double_bend_coupler")
    },
}


def _region(c: gf.Component) -> kf.kdb.Region:
    return kf.kdb.Region(c.begin_shapes_rec(c.kcl.layer(*WG))).merged()


def _min_spacing(r: kf.kdb.Region, limit: float) -> int | None:
    """Smallest space (dbu) between waveguides and between parts of one waveguide."""
    d = round(limit * 1000) + 1000
    between = r.isolated_check(d, False, kf.kdb.Metrics.Projection)
    within = r.notch_check(d, False, kf.kdb.Metrics.Projection)
    spaces = [e.distance() for e in between.each()]
    # notches below 100 nm are steps of the outline, not spaces
    spaces += [e.distance() for e in within.each() if e.distance() > 100]
    return min(spaces, default=None)


def _check(use: Callable[[ComponentSpec], Result], bend: ComponentSpec) -> None:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = use(bend)
    routing = [str(w.message) for w in caught if "Routing failed" in str(w.message)]
    assert not routing, routing

    c = result.component
    if len(getattr(c, "vinsts", [])):
        c.insert_vinsts()
    r = _region(c)
    cracks = r.isolated_check(CRACK, False, kf.kdb.Metrics.Projection).count()
    assert cracks == 0, f"{cracks} cracks"
    if result.polygons is not None:
        assert r.count() == result.polygons, "waveguide polygons"

    top = gf.Component()
    top.create_inst(c, kf.kdb.DCplxTrans(1, 17.3, False, 0.1234, 0.4321))
    rotated = _region(top)
    assert rotated.count() == r.count(), "polygons placed off-grid"
    assert rotated.isolated_check(CRACK, False, kf.kdb.Metrics.Projection).is_empty()

    if result.spacing is not None:
        spacing = _min_spacing(r, result.spacing)
        assert spacing is None or spacing >= round(result.spacing * 1000) - TOLERANCE

    if result.length is not None:
        requested, drawn = result.length
        assert drawn == pytest.approx(requested, abs=0.01)


def _params(
    bends: dict[str, ComponentSpec], uses: list[Callable[[ComponentSpec], Result]]
) -> list[Any]:
    params = []
    for use in uses:
        for name, bend in bends.items():
            issue = KNOWN_FAILURES.get((name, use.__name__))
            marks = [pytest.mark.xfail(reason=issue, strict=True)] if issue else []
            params.append(
                pytest.param(use, bend, id=f"{use.__name__}-{name}", marks=marks)
            )
    return params


@pytest.mark.parametrize(("use", "bend"), _params(MANHATTAN_BENDS, MANHATTAN_USES))
def test_manhattan_bend(use: Callable[[ComponentSpec], Result], bend: Any) -> None:
    _check(use, bend)


@pytest.mark.parametrize(("use", "bend"), _params(ALL_ANGLE_BENDS, ALL_ANGLE_USES))
def test_all_angle_bend(use: Callable[[ComponentSpec], Result], bend: Any) -> None:
    _check(use, bend)


def test_every_bend_is_classified() -> None:
    specs = [*MANHATTAN_BENDS.values(), *ALL_ANGLE_BENDS.values()]
    classified = {b for b in specs if isinstance(b, str)} | set(NOT_BENDS)
    cells = {name for name in gf.get_active_pdk().cells if name.startswith("bend_")}
    assert cells <= classified, sorted(cells - classified)
