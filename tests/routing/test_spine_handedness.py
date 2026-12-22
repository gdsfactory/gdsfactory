"""The side of a uniform band is a property of each spine, not of the batch."""

import json
from collections.abc import Callable
from pathlib import Path

import gdsfactory as gf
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
    assert not any(ref.mirrored for ref in list(c.insts)[2:])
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


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("method", ["pair", "adapter", "configured"])
def test_turn_is_relative_to_travel_not_the_offset_band(
    reverse: bool, method: str
) -> None:
    c = gf.Component()
    xs = offset_pair()
    pad = gf.c.straight(length=10, cross_section=xs)
    a, b = c << pad, c << pad
    b.rotate(90)
    b.dmove((60, 50))
    c.add_port("a", port=a["o1"], keep_mirror=True)
    c.add_port("b", port=b["o2"], keep_mirror=True)
    p, q = a["o2"], b["o1"]
    points = [(10, 0), (60, 0), (60, 50)]
    spine = gf.Spine(points[::-1], q, p) if reverse else gf.Spine(points, p, q)
    turns = []

    def bend(turn: float) -> gf.Component:
        turns.append(turn)
        return gf.c.bend_euler(
            radius=10 if turn > 0 else 5, angle=turn, cross_section=xs
        )

    if method == "configured":
        bends_and_straights(
            c,
            [spine],
            bend=json.dumps(bend(90).reference),
            bend_right=json.dumps(bend(-90).reference),
            straight=json.dumps(pad.reference),
        )
    else:
        if method == "adapter":
            runs = place_bends(c, spine, bend)
            assert turns == [-90 if reverse else 90]
        else:
            runs = place_bends_at_corners(c, spine, bend(90), bend(-90))
        assert runs[0].start is spine.start and runs[-1].end is spine.end
        assert not place_straights(c, runs, gf.c.straight)
    (corner,) = (ref for ref in c.insts if ref.cell.function_name == "bend_euler")
    assert corner.cell.settings["radius"] == (5 if reverse else 10)
    assert corner.cell.settings["angle"] == (-90 if reverse else 90)
    assert not any(ref.mirrored for ref in list(c.insts)[2:])
    assert len(c.get_netlist()["nets"]) == 4
    c.flatten(merge=True)
    for layer in ((1, 0), (2, 0)):
        (polygon,) = c.get_polygons_points(by="tuple")[layer]
        assert min(x for x, _ in polygon) == 0 and max(y for _, y in polygon) == 60


def test_fixed_cells_must_match_the_travel_profile() -> None:
    c = gf.Component()
    xs = offset_pair()
    spine = lane(c, xs, 0, 100, True, False)

    def fixed(profile: gf.CrossSection, turn: float) -> gf.Component:
        return gf.c.bend_euler(
            radius=10, angle=turn, cross_section=profile
        ).copy_anonymous()

    with pytest.raises(ValueError, match="travel_profile"):
        place_bends(c, spine, lambda turn: fixed(xs, turn))
    assert len(list(c.insts)) == 2
    runs = place_bends(c, spine, lambda turn: fixed(spine.travel_profile, turn))
    assert not place_straights(c, runs, gf.c.straight)
    c.flatten(merge=True)
    assert len(c.get_polygons_points(by="tuple")[(2, 0)]) == 1


def test_competing_bends_give_priority_to_the_first_turn_in_travel_order() -> None:
    # Two 10 µm bends compete for the 16 µm leg. Either choice must connect.
    xs = offset_pair()
    points = [(10, 0), (30, 0), (30, 45), (60, 45), (60, 61), (100, 61)]

    def routed(reverse: bool) -> gf.Component:
        c = gf.Component()
        ends = lane(c, xs, 0, 61, reverse, False)
        spine = gf.Spine(points[::-1] if reverse else points, ends.start, ends.end)
        work = [spine]
        for radius in (10, 5):
            work = place_bends_at_corners(
                c,
                work,
                gf.c.bend_euler(radius=radius, angle=90, cross_section=xs),
                gf.c.bend_euler(radius=radius, angle=-90, cross_section=xs),
            )
            assert work[0].start is spine.start and work[-1].end is spine.end
        assert not place_straights(c, work, gf.c.straight)
        c.flatten(merge=True)
        return c

    forward, backward = routed(False), routed(True)
    for layer in ((1, 0), (2, 0)):
        regions = []
        for route in (forward, backward):
            (polygon,) = route.get_polygons_points(by="tuple")[layer]
            region = gf.Component()
            region.add_polygon(polygon, layer)
            regions.append(region)
        assert gf.boolean(regions[0], regions[1], "xor", layer=layer).area(layer) > 0


def test_missing_hand_declines_without_reordering_the_leftover() -> None:
    c = gf.Component()
    xs = offset_pair()
    spine = lane(c, xs, 0, 100, True, False)
    right = gf.c.bend_euler(radius=10, angle=-90, cross_section=xs)
    first, last = place_bends_at_corners(c, spine, right)
    assert first.start is spine.start and last.end is spine.end
    assert len(list(c.insts)) == 3
    (declined,) = place_bends_at_corners(c, first, right)
    assert declined is first


def test_short_step_uses_the_unmirrored_cell() -> None:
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
    assert runs[0].start is spine.start and runs[-1].end is spine.end
    assert not place_straights(c, runs, gf.c.straight)
    assert not any(ref.mirrored for ref in list(c.insts)[2:])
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


def test_impossible_join_is_not_a_successful_route() -> None:
    c = gf.Component()
    pad = gf.c.straight(length=10, cross_section=offset_pair())
    a, b = c << pad, c << pad
    b.mirror_y()
    b.dmove((50, 0))
    with pytest.raises(ValueError, match="handedness"):
        gf.route(c, gf.Spine([(10, 0), (50, 0)], a["o2"], b["o1"]))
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
