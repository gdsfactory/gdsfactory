"""The side of a uniform band is a property of each spine, not of the batch."""

from collections.abc import Callable
from functools import partial
from pathlib import Path

import gdsfactory as gf
import gdsfactory.component_functions as cf
import pytest
from gdsfactory._materializers import (
    bends_and_straights,
    place_bends,
    place_bends_at_corners,
    place_extrude,
    place_sbends,
    place_straights,
)

Pass = Callable[[gf.Component, list[gf.Spine]], list[gf.Spine] | None]


@pytest.fixture(autouse=True)
def route_store(tmp_path: Path) -> None:
    gf.open_store(str(tmp_path / "store"))


@gf.xsection
def offset_pair() -> gf.CrossSection:
    return gf.CrossSection(
        "offset_pair", [((1, 0), -0.25, 0.25), ((2, 0), 0.25, 0.75)], domain="optical"
    )


def cells(c: gf.Component, spines: list[gf.Spine]) -> list[gf.Spine]:
    runs = []
    for spine in spines:
        xs = spine.start.cross_section
        runs.extend(
            place_bends(
                c,
                spine,
                lambda turn, xs=xs: gf.c.bend_euler(
                    radius=10, angle=turn, cross_section=xs
                ),
            )
        )
    return place_straights(c, runs, gf.c.straight)


def lane(
    c: gf.Component, xs: gf.CrossSection, y: int, dy: int, reverse: bool, flip: bool
) -> gf.Spine:
    pad = gf.c.straight(length=10, cross_section=xs)
    a, b = c << pad, c << pad
    if flip:
        a.mirror_y()
        b.mirror_y()
    a.dmove((0, y))
    b.dmove((100, y + dy))
    p, q = a["o2"], b["o1"]
    points = [(10, y), (55, y), (55, y + dy), (100, y + dy)]
    if reverse:
        return gf.Spine(points[::-1], q, p)
    return gf.Spine(points, p, q)


@pytest.mark.parametrize("method", [None, cells, place_extrude, bends_and_straights])
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("flip", [False, True])
def test_both_joints(method: Pass | None, reverse: bool, flip: bool) -> None:
    c = gf.Component()
    spine = lane(c, offset_pair(), 0, 100, reverse, flip)
    gf.route(c, spine, method)
    c.flatten(merge=True)
    polygons = c.get_polygons_points(by="tuple")
    assert [len(polygons[layer]) for layer in [(1, 0), (2, 0)]] == [1, 1]


@pytest.mark.parametrize("method", [cells, place_extrude])
@pytest.mark.parametrize("reverse_order", [False, True])
def test_mixed_batch(method: Pass, reverse_order: bool) -> None:
    c = gf.Component()
    symmetric = gf.get_cross_section("strip")
    spines = [
        lane(c, offset_pair(), 0, 100, True, False),
        lane(c, symmetric, 200, 100, True, True),
        lane(c, offset_pair(), 400, 100, False, False),
    ]
    if reverse_order:
        spines.reverse()
    calls = []

    def batch(target: gf.Component, work: list[gf.Spine]) -> list[gf.Spine] | None:
        calls.append(list(work))
        return method(target, work)

    gf.route(c, spines, batch)
    assert calls == [spines]
    c.flatten(merge=True)
    polygons = c.get_polygons_points(by="tuple")
    assert [len(polygons[layer]) for layer in [(1, 0), (2, 0)]] == [3, 2]
    for group in polygons.values():
        for poly in group:
            assert {0, 110} <= {x for x, _ in poly}


@pytest.mark.parametrize("method", [cells, None])
def test_symmetric_planned_route_does_not_change_side(method: Pass | None) -> None:
    def routed(flip: bool) -> gf.Component:
        c = gf.Component()
        template = lane(c, gf.get_cross_section("strip"), 0, 100, True, flip)
        p, q = template.start, template.end
        spine = gf.Spine(gf.route_spine(p, q, [(55, 100), (55, 0)]), p, q)
        gf.route(c, spine, method)
        assert all(not ref.mirrored for ref in list(c.insts)[2:])
        return c

    layer = (1, 0)
    normal, reflected = routed(False), routed(True)
    assert gf.boolean(normal, reflected, "xor", layer=layer).area(layer) == 0


@pytest.mark.parametrize("method", ["pair", "adapter", "single", "bundle"])
@pytest.mark.parametrize("reverse", [False, True])
def test_fixed_pair_keeps_the_same_physical_bend(method: str, reverse: bool) -> None:
    c = gf.Component()
    xs = offset_pair()
    pad = gf.c.straight(length=10, cross_section=xs)
    a, b = c << pad, c << pad
    b.rotate(90)
    b.dmove((60, 50))
    p, q = a["o2"], b["o1"]
    points = [(10, 0), (60, 0), (60, 50)]
    if reverse:
        p, q = q, p
        points.reverse()
    left = gf.c.bend_euler(radius=10, angle=90, cross_section=xs)
    right = gf.c.bend_euler(radius=5, angle=-90, cross_section=xs)
    # A different route radius must not rebuild the selected cell.
    if method == "single":
        gf.routing.route_single(
            c, p, q, cross_section=xs, bend=(left, right), radius=25
        )
    elif method == "bundle":
        gf.routing.route_bundle(
            c, [p], [q], cross_section=xs, bend=(left, right), radius=25
        )
    else:
        spine = gf.Spine(points, p, q)
        if method == "pair":
            runs = place_bends_at_corners(c, spine, left, right)
        else:
            runs = place_bends(c, spine, lambda turn: left if turn > 0 else right)
        assert runs[0].start is p and runs[-1].end is q
        assert not place_straights(c, runs, gf.c.straight)
    placed = list(c.insts)[2:]
    assert len(placed) == 3
    assert all(ref.mirrored == p.mirror for ref in placed)
    (corner,) = (ref for ref in placed if ref.cell.function_name == "bend_euler")
    assert corner.cell.name == left.name
    assert corner.cell.settings["radius"] == 10
    c.flatten(merge=True)
    (band,) = c.get_polygons_points(by="tuple")[(2, 0)]
    assert min(x for x, _ in band) == 0 and max(y for _, y in band) == 60


def test_bundle_mixes_live_and_fixed_hands_per_lane() -> None:
    c = gf.Component()
    xs = offset_pair()
    lanes = [lane(c, xs, 0, 100, False, False), lane(c, xs, 250, 100, False, True)]
    right = gf.c.bend_euler(radius=5, angle=-90, cross_section=xs)
    routes = gf.routing.route_bundle(
        c,
        [spine.start for spine in lanes],
        [spine.end for spine in lanes],
        cross_section=xs,
        bend=(partial(cf.bend_euler, p=0.4), right),
        straight=partial(cf.straight, npoints=4),
        radius=15,
    )
    # A partial of an SDK implementation still places the public cell.
    left = gf.c.bend_euler(radius=15, p=0.4, cross_section=xs)
    for route, spine in zip(routes, lanes, strict=True):
        reflected = spine.start.mirror
        assert all(ref.mirrored == reflected for ref in route.instances)
        cells = [ref.cell for ref in route.instances]
        bends = [cell.name for cell in cells if cell.function_name == "bend_euler"]
        expected = [left.name, right.name]
        assert bends == (expected[::-1] if reflected else expected)
        runs = [cell for cell in cells if cell.function_name == "straight"]
        assert runs and all(cell.settings["npoints"] == 4 for cell in runs)
    c.flatten(merge=True)
    polygons = c.get_polygons_points(by="tuple")
    assert [len(polygons[layer]) for layer in [(1, 0), (2, 0)]] == [2, 2]


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("built", [False, True])
def test_single_fixed_bend_cannot_flip_the_band(reverse: bool, built: bool) -> None:
    c = gf.Component()
    xs = offset_pair()
    spine = lane(c, xs, 0, 100, reverse, False)
    factory = partial(gf.c.bend_euler, angle=90, cross_section=xs)
    left = factory(radius=10) if built else factory
    with pytest.raises(ValueError, match="bend handedness"):
        gf.routing.route_single(c, spine.start, spine.end, cross_section=xs, bend=left)
    assert c.element_count() == 2


def test_short_step_reflects_the_cell_not_the_displacement() -> None:
    c = gf.Component()
    xs = offset_pair()
    spine = lane(c, xs, 0, 5, True, False)
    runs = place_sbends(
        c,
        spine,
        lambda offset: gf.c.bend_s(size=(30, offset), cross_section=xs),
        max_offset=10,
    )
    assert len(runs) == 2
    assert not place_straights(c, runs, gf.c.straight)
    c.flatten(merge=True)
    assert len(c.get_polygons_points(by="tuple")[(2, 0)]) == 1


def test_reversed_sweep_keeps_named_ports_at_the_requested_ends() -> None:
    c = gf.Component()
    spine = lane(c, offset_pair(), 0, 100, True, False)
    place_extrude(c, spine, ports=("in", "out"))
    assert c["in"].center == spine.start.center
    assert c["out"].center == spine.end.center
    assert not c["in"].mirror and c["out"].mirror


@pytest.mark.parametrize("method", [None, cells])
@pytest.mark.parametrize("reverse", [False, True])
def test_inward_interface_keeps_its_owner_and_outward_aperture(
    method: Pass | None, reverse: bool
) -> None:
    c = gf.Component()
    xs = offset_pair()
    pad = c << gf.c.straight(length=10, cross_section=xs)
    pad.dmove((100, 0))
    c.add_port("in", center=(0, 0), orientation=180, cross_section=xs, mirror=True)
    p, q = c.ports["in"].inward(), pad["o1"]
    assert not p.is_free and not p.mirror and p.angle == 0
    if reverse:
        p, q = q, p
    gf.route(c, gf.Spine(gf.route_spine(p, q), p, q), method)
    assert c.ports["in"].angle == 180 and c.ports["in"].mirror
    c.flatten(merge=True)
    (band,) = c.get_polygons_points(by="tuple")[(2, 0)]
    assert {y for _, y in band} == {-0.75, -0.25}


@pytest.mark.parametrize(
    ("method", "explicit"),
    [
        ("route", False),
        ("single", False),
        ("single", True),
        ("bundle", False),
        ("bundle", True),
    ],
)
def test_impossible_join_is_not_a_successful_route(method: str, explicit: bool) -> None:
    c = gf.Component()
    xs = offset_pair()
    pad = gf.c.straight(length=10, cross_section=xs)
    a, b = c << pad, c << pad
    b.mirror_y()
    b.dmove((50, 0))
    p, q = a["o2"], b["o1"]
    profile = xs if explicit else None
    with pytest.raises(ValueError, match="handedness"):
        if method == "bundle":
            gf.routing.route_bundle(c, [p], [q], cross_section=profile)
        elif method == "single":
            gf.routing.route_single(c, p, q, cross_section=profile)
        else:
            gf.route(c, gf.Spine([(10, 0), (50, 0)], p, q))
    assert c.element_count() == 2


@pytest.mark.parametrize("start_known", [True, False])
def test_configured_sweep_uses_serialized_frames(start_known: bool) -> None:
    c = gf.Component()
    gf._materialize_config(
        c,
        {"kind": {"polygons": {}}},
        [(50, 0), (10, 0)],
        from_=offset_pair(),
        frames=(
            {"angle": 180, "mirror": True} if start_known else None,
            {"angle": 0, "mirror": False},
        ),
    )
    (band,) = c.get_polygons_points(by="tuple")[(2, 0)]
    assert {y for _, y in band} == {-0.75, -0.25}


@pytest.mark.parametrize("method", [cells, None])
def test_two_conductors_survive_export(method: Pass | None, tmp_path: Path) -> None:
    layer = (4589, 0)
    xs = gf.cross_section.cross_section(
        width=None, sections=((layer, -1, 1), (layer, 3, 5)), domain="optical"
    )
    c = gf.Component()
    spine = lane(c, xs, 0, 100, True, False)
    a, b = c.insts
    c.add_port("left", port=a["o1"], keep_mirror=True)
    c.add_port("right", port=b["o2"], keep_mirror=True)
    gf.route(c, spine, method)
    c.flatten(merge=True)
    regions = c.get_polygons_points(by="tuple")[layer]
    assert len(regions) == 2
    for poly in regions:
        conductor = gf.Component()
        conductor.add_polygon(poly, layer)
        y = min(y for _, y in poly) + 1
        assert y in (0, -4)
        for x, cy in [(0, y), (109, y + 100)]:
            probe = gf.Component()
            probe.add_rectangle(layer, x, cy - 0.5, x + 1, cy + 0.5)
            assert gf.boolean(probe, conductor, "not", layer=layer).area(layer) == 0
    for read in (
        gf.import_gds(c.write_gds(tmp_path / "route.gds")),
        gf.import_oas(c.write_oas(tmp_path / "route.oas")),
    ):
        assert gf.boolean(c, read, "xor", layer=layer).area(layer) == 0
        for name in ("left", "right"):
            assert read[name].mirror == c[name].mirror
            assert read[name].center == c[name].center
            assert read[name].angle == c[name].angle
            assert read[name].cross_section == c[name].cross_section
