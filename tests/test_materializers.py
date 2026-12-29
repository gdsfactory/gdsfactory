"""Tests for the spine materializer passes (`gdsfactory._materializers`).

These are the passes a project declares a `@gdsfactory.materializer` from: recognise a pattern on a spine, place a thing, split, hand the rest on.
Run under `just python-test`.

"""

import json
import os
import tempfile
from functools import partial
from typing import cast

import gdsfactory as gf
import numpy as np
import pytest
from gdsfactory._materializers import (
    Spine,
    UnplacedError,
    chain,
    link,
    place,
    place_all,
    place_bends,
    place_bends_at_corners,
    place_crossings,
    place_extrude,
    place_sbends,
    place_straights,
    place_taper_polygon,
)


def _open_store() -> None:
    gf.open_store(os.path.join(tempfile.mkdtemp(), "store.gdsf"))


def _widths(component: gf.Component) -> list[tuple[float, float]]:
    """`(x, width)` at every polygon vertex column, for the taper checks."""
    out = set()
    for polygons in component.get_polygons_points().values():
        for polygon in polygons:
            points = np.asarray(polygon, dtype=float)
            for x in np.round(points[:, 0], 3):
                ys = points[np.abs(points[:, 0] - x) < 1e-6][:, 1]
                out.add((float(x), round(float(ys.max() - ys.min()), 3)))
    return sorted(out)


def test_bends_and_straights_on_a_manhattan_spine() -> None:
    """The optical passes place a bend and two straights on an L, all as
    references (the cell world), and leave nothing behind."""
    _open_store()
    base = gf.get_cross_section("strip")
    bend = gf.get_component(
        "gdsfactory.components.bends.bend_euler.bend_euler",
        radius=5.0,
        cross_section=base,
    )
    # The generic cells expose a bare `rect`, so take the profile they actually
    # carry: a span's two ends are uniform when they are that same
    # cross-section.
    xs = bend.ports["o1"].cross_section
    spine = Spine(np.array([[0.0, 0.0], [20.0, 0.0], [20.0, 20.0]]), xs, xs)
    straight = gf.get_cell("gdsfactory.components.waveguides.straight.straight")

    component = gf.Component("route")
    leftover = place_bends_at_corners(component, spine, bend)
    leftover = place_straights(component, leftover, straight)

    assert leftover == []
    assert len(list(component.insts)) == 3
    assert component.element_count() == 3


def test_place_extrude_is_polygons_not_instances() -> None:
    """The electrical pass sweeps the profile as the component's own geometry,
    with no references at all."""
    _open_store()
    xs = gf.get_cross_section("strip")
    spine = Spine(np.array([[0.0, 0.0], [20.0, 0.0]]), xs, xs)

    component = gf.Component("wire")
    leftover = place_extrude(component, spine)

    assert leftover == []
    assert len(list(component.insts)) == 0
    assert component.element_count() == 1


def test_a_width_change_is_a_real_taper() -> None:
    """`place_taper_polygon` + `place_extrude` produce a bounded taper (the
    width changes over its length), not a neck to the narrowest core."""
    _open_store()
    x05 = gf.get_cross_section("strip", width=0.5)
    x10 = gf.get_cross_section("strip", width=1.0)
    spine = Spine(np.array([[0.0, 0.0], [20.0, 0.0]]), x05, x10)

    def taper(
        xs1: gf.cross_section.CrossSectionSpec,
        xs2: gf.cross_section.CrossSectionSpec,
        slope: float = 0.2,
    ) -> float:
        return abs(xs2.width - xs1.width) / slope

    component = gf.Component("taper")
    leftover = place_taper_polygon(component, spine, taper, prefer=lambda xs: -xs.width)
    leftover = place_extrude(component, leftover)

    assert leftover == []
    # The taper is placed at the far end (the narrow 0.5 end is preferred), so
    # the width is 0.5 up to x=17.5 and 1.0 at x=20: a real taper.
    assert _widths(component) == [(0.0, 0.5), (17.5, 0.5), (20.0, 1.0)]


def test_place_all_raises_on_a_leftover() -> None:
    """`place_all` is the checked terminal: a transition no pass claims is a
    leftover, and `place_all` reports it."""
    _open_store()
    x05 = gf.get_cross_section("strip", width=0.5)
    x10 = gf.get_cross_section("strip", width=1.0)
    spine = Spine(np.array([[0.0, 0.0], [20.0, 0.0]]), x05, x10)
    straight = gf.get_cell("gdsfactory.components.waveguides.straight.straight")

    try:
        place_all(
            gf.Component("route"), partial(place_straights, straight=straight), spine
        )
    except UnplacedError as error:
        assert "could not be placed" in str(error)
    else:  # pragma: no cover - the route must not fully materialize
        raise AssertionError("a transition with no taper pass should be a leftover")


def test_the_decorator_declares_a_domain_and_a_junction_capability() -> None:
    """`@gdsfactory.materializer` accepts `domain=` and `handles_junctions=`, the
    declaration a host reads before realizing."""
    _open_store()

    @gf.materializer(domain="optical", handles_junctions=True)
    def a_materializer(
        c: "gf.Component", spines: "list[gf.Spine]", radius: "float" = 10.0
    ) -> None:  # never called; the declaration is read
        return None

    assert a_materializer.domain == "optical"
    assert a_materializer.handles_junctions is True

    @gf.materializer
    def an_undeclared(
        c: "gf.Component", spines: "list[gf.Spine]", radius: "float" = 10.0
    ) -> None:
        return None

    assert an_undeclared.domain is None
    assert an_undeclared.handles_junctions is None


def test_materialize_config_runs_a_function_materializer() -> None:
    """A `function` config runs the named materializer's implementation with a
    Spine over the route's points."""
    _open_store()

    def implementation(
        component: gf.Component, spines: "list[gf.Spine]", radius: float = 10.0
    ) -> None:
        for spine in spines:
            gf.extrude(component, spine.start.cross_section, spine.points)

    name = "test.unit.function_materializer"
    gf._gdsf.register_factory("materializer", name, implementation)
    config = {
        "applies_to": [],
        "kind": {"function": {"name": name, "params": json.dumps({"radius": 10.0})}},
    }
    component = gf.Component("route")
    gf._materialize_config(
        component,
        config,
        [(0.0, 0.0), (10.0, 0.0)],
        from_=gf.get_cross_section("strip"),
        to=None,
    )
    assert len(list(component.insts)) == 0
    assert component.element_count() == 1


def test_the_new_shape_materializer_is_the_implementation() -> None:
    """`@gdsfactory.materializer` on `(c, spines, **config)` returns a configured
    materializer whose call runs the function."""
    _open_store()

    @gf.materializer(domain="optical")
    def a_route(
        c: "gf.Component", spines: "list[gf.Spine]", width: "float" = 0.5
    ) -> None:
        for spine in spines:
            gf.extrude(c, spine.start.cross_section, spine.points)

    materializer = a_route.configure()  # the declared defaults
    config = materializer.config()
    assert config["kind"]["function"]["name"] == a_route.materializer_name
    assert "applies_to" not in config

    component = gf.Component("new_shape")
    strip = gf.get_cross_section("strip")
    gf.route(component, gf.Spine([(0.0, 0.0), (10.0, 0.0)], strip, strip), materializer)
    assert len(list(component.insts)) == 0
    assert component.element_count() == 1

    # The serializable config runs the implementation too (a host's path).
    routed = gf.Component("from_config")
    gf._materialize_config(
        routed,
        config,
        [(0.0, 0.0), (10.0, 0.0)],
        from_=gf.get_cross_section("strip"),
        to=None,
    )
    assert routed.element_count() == 1


def test_chain_treats_a_none_return_as_no_leftovers() -> None:
    """A pass that places everything may `return None`, as `place` allows;
    `chain` reads that as no leftovers rather than failing on `list(None)`."""
    _open_store()
    xs = gf.get_cross_section("strip")
    spine = Spine(np.array([[0.0, 0.0], [20.0, 0.0]]), xs, xs)

    def everything(component: gf.Component, spines: "list[gf.Spine]") -> None:
        place_extrude(component, spines)

    component = gf.Component("chained")
    assert chain(everything)(component, spine) == []
    assert place(component, chain(everything), spine) == []


def test_a_straight_length_is_on_the_grid() -> None:
    """`place_straights` snaps the length, so float noise from the spine keys
    the same straight cell as the clean length."""
    _open_store()
    xs = gf.get_cross_section("strip")
    lengths = []

    def straight(
        length: float, cross_section: gf.cross_section.CrossSectionSpec | None = None
    ) -> gf.Component:
        lengths.append(length)
        return gf.get_component(
            "gdsfactory.components.waveguides.straight.straight",
            length=length,
            cross_section=cross_section,
        )

    spine = Spine(np.array([[0.0, 0.0], [10.0 + 1e-9, 0.0]]), xs, xs)
    leftover = place_straights(gf.Component("snapped"), spine, straight)

    assert leftover == []
    assert lengths == [10.0]


def test_same_profile_accepts_cross_section_objects() -> None:
    """A declared materializer's `Spine` carries `CrossSection` objects, so the
    route-ends check takes them as well as references."""
    _open_store()
    x05 = gf.get_cross_section("strip", width=0.5)
    x10 = gf.get_cross_section("strip", width=1.0)

    assert gf._same_profile(x05, gf.get_cross_section("strip", width=0.5))
    assert not gf._same_profile(x05, x10)


def test_a_non_straight_span_is_a_leftover_not_an_error() -> None:
    """A pass declines a span it cannot place instead of raising over it: the
    straight pass hands a cornered span straight back."""
    _open_store()
    xs = gf.get_cross_section("strip")
    straight = gf.get_cell("gdsfactory.components.waveguides.straight.straight")
    spine = Spine(np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0]]), xs, xs)

    assert place_straights(gf.Component("cornered"), spine, straight) == [spine]


def test_a_bend_that_does_not_fit_is_a_leftover_not_an_error() -> None:
    """A corner whose legs are too short for the bend hands the whole spine on:
    the pass declines, it does not raise, and it places nothing."""
    _open_store()
    xs = gf.get_cross_section("strip")
    bend = gf.get_component(
        "gdsfactory.components.bends.bend_euler.bend_euler",
        radius=20.0,
        cross_section=xs,
    )
    # An L whose legs are 5 um, far shorter than the bend's tangents.
    spine = Spine(np.array([[0.0, 0.0], [5.0, 0.0], [5.0, 5.0]]), xs, xs)

    component = gf.Component("too_tight")
    leftover = place_bends_at_corners(component, spine, bend)

    assert leftover == [spine]
    assert component.element_count() == 0
    assert len(list(component.insts)) == 0


@pytest.mark.parametrize("fixed", [True, False])
def test_wire_bend_pass_uses_both_port_positions(fixed: bool) -> None:
    _open_store()
    bend = gf.c.wire_corner()
    xs = bend.ports["e1"].cross_section
    c = gf.Component()
    place_turns = (
        partial(place_bends_at_corners, bend=bend)
        if fixed
        else partial(place_bends, bend=lambda turn: bend)
    )
    # Two 5 um tangents cannot share a 9 um middle leg: the earlier bend goes
    # in, and the stretch around the later one comes back instead of the whole
    # spine -- a smaller pass can then claim it.
    tight = Spine([(0, 0), (20, 0), (20, 9), (40, 9)], xs, xs)
    leftover = place_turns(c, tight, in_port="e1", out_port="e2")
    (placed,) = c.insts
    assert placed.ports["e1"].center == (15, 0)
    assert [one.points.tolist() for one in leftover] == [
        [[0.0, 0.0], [15.0, 0.0]],
        [[20.0, 5.0], [20.0, 9.0], [40.0, 9.0]],
    ]

    exact = Spine([(0, 0), (20, 0), (20, 10), (40, 10)], xs, xs)
    component = gf.Component("exact")
    first, last = place_turns(component, exact, in_port="e1", out_port="e2")
    left, right = component.insts
    assert first.end.center == left.ports["e1"].center == (15, 0)
    assert left.ports["e2"].center == right.ports["e1"].center == (20, 5)
    assert last.start.center == right.ports["e2"].center == (25, 10)


@pytest.mark.parametrize("fixed", [True, False])
def test_bend_pass_rejects_wrong_exit_heading(fixed: bool) -> None:
    _open_store()
    bend = gf.c.bend_euler(angle=45)
    xs = bend.ports["o1"].cross_section
    spine = Spine([(0, 0), (20, 0), (20, 20)], xs, xs)
    c = gf.Component()
    with pytest.raises(ValueError, match="turn"):
        if fixed:
            place_bends_at_corners(c, spine, bend)
        else:
            place_bends(c, spine, lambda turn: bend)
    assert not list(c.insts)


def test_the_bend_pass_places_the_corners_that_fit() -> None:
    """One corner too tight for the radius does not cost the whole spine: the
    corners that fit are placed and only the tight stretch is handed on."""
    _open_store()
    xs = gf.get_cross_section("strip")
    bend = gf.get_component(
        "gdsfactory.components.bends.bend_euler.bend_euler",
        radius=10.0,
        cross_section=xs,
    )
    # Two opposite corners 5 um apart: neither has room for the 10 um tangents,
    # while the corner at (40, 0) has 40 um on both sides.
    spine = Spine(
        np.array([[0.0, 0.0], [40.0, 0.0], [40.0, 40.0], [45.0, 40.0], [45.0, 80.0]]),
        xs,
        xs,
    )

    component = gf.Component("granular")
    leftover = place_bends_at_corners(component, spine, bend)

    assert len(list(component.insts)) == 1
    assert [one.points.tolist() for one in leftover] == [
        [[0.0, 0.0], [30.0, 0.0]],
        [[40.0, 10.0], [40.0, 40.0], [45.0, 40.0], [45.0, 80.0]],
    ]


def test_a_smaller_bend_claims_only_the_tight_stretch() -> None:
    """The leftover of one bend pass is a work-list for the next: a second pass
    with a radius that fits the tight jog claims that stretch alone, and nothing
    is placed twice."""
    _open_store()
    # A radius minimum low enough that the second pass may use a 2 um bend.
    xs = gf.cross_section.strip(radius_min=1.0)
    big = gf.get_component(
        "gdsfactory.components.bends.bend_euler.bend_euler",
        radius=10.0,
        cross_section=xs,
    )
    small = gf.get_component(
        "gdsfactory.components.bends.bend_euler.bend_euler",
        radius=2.0,
        cross_section=xs,
    )
    small_right = gf.get_component(
        "gdsfactory.components.bends.bend_euler.bend_euler",
        radius=2.0,
        angle=-90.0,
        cross_section=xs,
    )
    straight = gf.get_cell("gdsfactory.components.waveguides.straight.straight")
    spine = Spine(
        np.array([[0.0, 0.0], [40.0, 0.0], [40.0, 40.0], [45.0, 40.0], [45.0, 80.0]]),
        xs,
        xs,
    )

    component = gf.Component("fallback")
    leftover = place_bends_at_corners(component, spine, big)
    assert len(list(component.insts)) == 1
    leftover = place_bends_at_corners(component, leftover, small, small_right)
    assert len(list(component.insts)) == 3  # the tight pair, and nothing twice
    assert place_straights(component, leftover, straight) == []
    # Three bends and four straights: every span is claimed exactly once.
    assert len(list(component.insts)) == 7


def test_a_tight_transitioning_jog_declines_instead_of_raising() -> None:
    """The former `smooth` limitation: a jog too tight for a bend *and* a
    cross-section transition. The bend pass declines it, and so do the taper
    and straight passes, so the chain reports an unplaced spine instead of an
    internal geometry error."""
    _open_store()
    x05 = gf.get_cross_section("strip", width=0.5)
    x10 = gf.get_cross_section("strip", width=1.0)
    bend = gf.get_component(
        "gdsfactory.components.bends.bend_euler.bend_euler",
        radius=20.0,
        cross_section=x05,
    )
    straight = gf.get_cell("gdsfactory.components.waveguides.straight.straight")
    spine = Spine(np.array([[0.0, 0.0], [5.0, 0.0], [5.0, 5.0]]), x05, x10)

    component = gf.Component("tight_transition")
    leftover = place_bends_at_corners(component, spine, bend)
    assert leftover == [spine]
    # Neither the straight pass claims it, either.
    assert place_straights(component, leftover, straight) == [spine]


def test_a_bend_too_large_for_its_leg_keeps_the_neighbour_that_fits() -> None:
    """Two bends of different sizes share a leg. The larger one cannot be
    honoured there, so it goes; the smaller one fits and stays placed."""
    _open_store()
    xs = gf.get_cross_section("strip")
    big = gf.c.bend_euler(radius=15)
    small = gf.c.bend_euler(radius=5, angle=-90)
    # Opposite corners 12 um apart: the 15 um bend needs 15 of that leg, the
    # 5 um bend needs 5.
    spine = Spine([(0, 0), (40, 0), (40, 12), (80, 12)], xs, xs)

    component = gf.Component("unequal_bends")
    leftover = place_bends(component, spine, lambda turn: big if turn > 0 else small)

    assert [inst.cell.settings["radius"] for inst in component.insts] == [5.0]
    assert [one.points.tolist() for one in leftover] == [
        [[0.0, 0.0], [40.0, 0.0], [40.0, 7.0]],
        [[45.0, 12.0], [80.0, 12.0]],
    ]


def _merged(component: gf.Component) -> dict[tuple[int, int], int]:
    """Polygon count per layer after welding the placed cells together."""
    flat = gf.Component("flat")
    flat << component
    flat.flatten(merge=True)
    return {layer: len(polygons) for layer, polygons in flat.get_polygons().items()}


def test_handed_bends_keep_an_asymmetric_band_continuous() -> None:
    """A bend built for the *signed* turn never reflects, so an asymmetric
    profile's off-core band stays on one side: one band polygon, not three."""
    _open_store()

    @gf.xsection
    def asym_xs(width: "float" = 0.5, band: "float" = 0.5) -> gf.CrossSection:
        return gf.CrossSection(
            "asym_xs",
            [((1, 0), -width / 2, width / 2), ((2, 0), width / 2, width / 2 + band)],
        )

    asym = asym_xs()
    cell = "gdsfactory.components.bends.bend_euler.bend_euler"
    bend = gf.get_component(cell, radius=5.0, angle=90.0, cross_section=asym)
    bend_reflected = gf.get_component(cell, radius=5.0, angle=-90.0, cross_section=asym)
    straight = gf.get_cell("gdsfactory.components.waveguides.straight.straight")
    spine = Spine(
        np.array([[0.0, 0.0], [20.0, 0.0], [20.0, 20.0], [40.0, 20.0]]), asym, asym
    )

    component = gf.Component("asymmetric")
    leftover = place_bends_at_corners(component, spine, bend, bend_reflected)
    leftover = place_straights(component, leftover, straight)

    assert leftover == []
    assert all(not inst.mirrored for inst in component.insts)
    assert _merged(component) == {(1, 0): 1, (2, 0): 1}


def test_place_sbends_takes_a_signed_offset() -> None:
    """The S-bend adapter builds the handed cell for a signed offset, so a step
    either way places without a mirrored reference."""
    _open_store()
    straight = gf.get_cell("gdsfactory.components.waveguides.straight.straight")
    # The cross-section the cells actually carry (a bare `rect` otherwise).
    strip = (
        gf.get_component(
            "gdsfactory.components.waveguides.straight.straight", length=10.0
        )
        .ports["o1"]
        .cross_section
    )

    def sbend(offset: float) -> gf.Component:
        length = max(4.0 * abs(offset), 10.0)
        return gf.get_component(
            "gdsfactory.components.bends.bend_s.bend_s",
            size=(length, offset),
            cross_section=strip,
        )

    for dy in (8.0, -8.0):
        spine = Spine(
            np.array([[0.0, 0.0], [30.0, 0.0], [30.0, dy], [60.0, dy]]), strip, strip
        )
        component = gf.Component(f"step{dy}")
        leftover = place_sbends(component, spine, sbend, max_offset=20.0)
        leftover = place_straights(component, leftover, straight)
        assert leftover == []
        assert all(not inst.mirrored for inst in component.insts)
        assert any(inst.cell.function_name == "bend_s" for inst in component.insts)


def test_place_crossings_places_without_a_mirror() -> None:
    """A centered, symmetric crossing needs no reflection to seat its arms."""
    _open_store()
    straight = gf.get_cell("gdsfactory.components.waveguides.straight.straight")
    crossing = gf.get_component("gdsfactory.components.crossings.crossing.crossing")
    strip = crossing.ports["o1"].cross_section
    horizontal = Spine(np.array([[-15.0, 0.0], [15.0, 0.0]]), strip, strip)
    vertical = Spine(np.array([[0.0, -15.0], [0.0, 15.0]]), strip, strip)

    component = gf.Component("crossing")
    leftover = place_crossings(
        component, [horizontal, vertical], lambda angle: crossing
    )
    leftover = place_straights(component, leftover, straight)

    assert leftover == []
    assert all(not inst.mirrored for inst in component.insts)
    assert any(inst.cell.function_name == "crossing" for inst in component.insts)


def test_spine_resolves_string_cross_section_and_rejects_invalid_ends() -> None:
    """A string cross-section end resolves to a `CrossSection`; a non-spec raises."""
    import pytest

    _open_store()
    spine = Spine([(0.0, 0.0), (10.0, 0.0)], "strip", "strip")
    assert isinstance(spine.start.cross_section, gf.CrossSection)
    assert spine.start.cross_section == gf.get_cross_section("strip")
    assert spine.start.is_free and spine.end.is_free
    assert spine.uniform

    with pytest.raises(ValueError):
        Spine([(0.0, 0.0), (10.0, 0.0)], 123, 123)


def test_spine_points_cannot_move_after_the_endpoint_check() -> None:
    """A spine owns a read-only copy of its points: neither the caller's array
    nor `spine.points` can move an endpoint away from its port after
    construction checked them."""
    _open_store()
    xs = gf.get_cross_section("strip")
    points = np.array([[0.0, 0.0], [50.0, 0.0], [50.0, 40.0]])
    spine = Spine(points, xs, xs)

    points[0] = (5.0, 5.0)
    assert spine.points[0].tolist() == [0.0, 0.0]
    assert not np.shares_memory(spine.points, points)

    with pytest.raises(ValueError, match="read-only"):
        spine.points[0] = (5.0, 5.0)
    assert tuple(spine.start.center) == (0.0, 0.0)

    # A placed route keeps its own copy too, apart from the spine it covers.
    component = gf.Component("read_only_route")
    port1 = gf.Port("a", center=(0, 0), orientation=180, cross_section=xs)
    port2 = gf.Port("b", center=(60, 40), orientation=0, cross_section=xs)
    route = gf.routing.route_single(component, port1, port2, cross_section=xs)
    with pytest.raises(ValueError, match="read-only"):
        route.points[0] = (5.0, 5.0)
    with pytest.raises(ValueError, match="read-only"):
        route.backbone[0] = (5.0, 5.0)


def test_an_edited_copy_keeps_a_profile_less_spine_profile_less() -> None:
    """`dataclasses.replace` documents how to edit a spine. A spine built from
    raw points has no profile, so its passes accept a bend below strip's
    minimum; the copy must not gain the synthetic ports' profile and start
    declining that bend."""
    import dataclasses

    _open_store()
    bare = Spine(np.array([[0.0, 0.0], [40.0, 0.0], [40.0, 40.0]]), None, None)
    edited = dataclasses.replace(bare, points=bare.points.copy())

    assert bare._radius_profile is None
    assert edited._radius_profile is None

    bend = gf.c.bend_euler(radius=2, cross_section=gf.cross_section.strip(radius_min=1))
    for spine in (bare, edited):
        component = gf.Component("profile_less")
        place_bends_at_corners(component, spine, bend)
        assert len(list(component.insts)) == 1


def test_a_placed_route_is_not_placed_again() -> None:
    """A `Route` holds the spine it covers instead of being one: the passes,
    `chain`, `place` and `gf.route` refuse it, so a finished route is never
    placed a second time, and `route.spine` places the polyline on purpose."""
    _open_store()
    xs = gf.components.straight(length=1).ports["o1"].cross_section
    bend = gf.components.bend_euler(radius=10)
    component = gf.Component("placed_once")
    port1 = gf.Port("a", center=(0, 0), orientation=180, cross_section=xs)
    port2 = gf.Port("b", center=(60, 40), orientation=0, cross_section=xs)
    route = gf.routing.route_single(component, port1, port2, cross_section=xs)
    placed = len(list(component.insts))

    assert not isinstance(route, Spine)
    assert isinstance(route.spine, Spine)
    assert route.points is route.spine.points
    assert route.start is route.spine.start and route.end is route.spine.end
    assert route.length == route.spine.length

    bends_then_straights = chain(
        partial(place_bends_at_corners, bend=bend),
        partial(place_straights, straight=gf.components.straight),
    )
    # What a caller might pass by mistake; the type checker flags it too.
    one = cast("Spine", route)
    several = cast("list[Spine]", [route])
    for attempt in (
        lambda: place_bends_at_corners(component, one, bend),
        lambda: place_bends_at_corners(component, several, bend),
        lambda: bends_then_straights(component, one),
        lambda: place(component, bends_then_straights, several),
        lambda: gf.route(component, one),
        lambda: gf.route(component, several),
    ):
        with pytest.raises(TypeError, match="already placed.*`.spine`"):
            attempt()
    assert len(list(component.insts)) == placed

    again = gf.Component("placed_again")
    assert place(again, bends_then_straights, route.spine) == []
    assert len(list(again.insts)) == placed


def test_free_port_preserves_anonymous_cross_section_and_off_grid_center() -> None:
    """A bare `gf.Port` preserves anonymous multi-band cross-sections losslessly
    and keeps exact off-grid coordinates for non-Manhattan cuts."""
    asym = gf.CrossSection(
        "asym",
        [((1, 0), -0.25, 0.25), ((2, 5), 0.25, 1.0)],
        radius_min=5.0,
        domain="optical",
    )
    pt = (1.23456, -2.34567)
    port = gf.Port(center=pt, orientation=20.0, cross_section=asym)
    assert port.is_free
    assert port.cross_section == asym
    assert port.cross_section.bands() == asym.bands()
    assert port.cross_section.domain == "optical"
    assert port.cross_section.radius_min == 5.0
    assert abs(port.center[0] - pt[0]) < 1e-12
    assert abs(port.center[1] - pt[1]) < 1e-12

    # Round-trips through a component port too (even without a factory).
    c = gf.Component("anon_xs_port")
    added = c.add_port("o1", 0.0, 0.0, 0.0, asym)
    assert not added.is_free
    assert c.ports["o1"].cross_section == asym


def test_place_taper_polygon_collapses_sub_grid_remnant() -> None:
    """A polygon taper within half a grid step of the span leaves no sub-grid
    leftover and still links the spine's two ends."""
    from gdsfactory._materializers import place_taper_polygon

    _open_store()
    c = gf.Component("taper_polygon_near_full")
    p1 = c.add_ref(gf.components.pad(size=(20.0, 20.0)), name="p1")
    p2 = c.add_ref(gf.components.pad(size=(10.0, 10.0)), name="p2")
    p2.move((30.0, 0.0))
    a, b = p1.ports["e3"], p2.ports["e1"]
    span = float(b.center[0] - a.center[0])
    spine = Spine([a.center, b.center], a, b)

    leftover = place_taper_polygon(c, spine, taper=lambda _a, _b: span - 2e-4)
    assert leftover == []
    nets = c.get_circuit()["nets"]
    assert len(nets) == 1


def test_a_route_that_cannot_be_placed_leaves_nothing_behind() -> None:
    """An atomic run copies its work over only when every spine was placed, so
    a route is never half-built: a leftover, or a materializer that raises
    part-way, leaves the component as it was."""
    _open_store()
    xs = gf.get_cross_section("strip")
    bend = gf.get_component(
        "gdsfactory.components.bends.bend_euler.bend_euler",
        radius=5.0,
        cross_section=xs,
    )
    straight = gf.get_cell("gdsfactory.components.waveguides.straight.straight")
    bends_and_straights = chain(
        partial(place_bends_at_corners, bend=bend),
        partial(place_straights, straight=straight),
    )

    def spine(points: list[tuple[float, float]]) -> Spine:
        return Spine(points, xs, xs)

    placeable = spine([(0.0, 0.0), (40.0, 0.0), (40.0, 20.0), (80.0, 20.0)])
    # A jog shorter than two 10 µm bends: no pass can place the corners.
    too_tight = spine([(0.0, 60.0), (4.0, 60.0), (4.0, 100.0), (40.0, 100.0)])

    component = gf.Component("nothing_left")
    with pytest.raises(UnplacedError):
        place_all(component, bends_and_straights, [placeable, too_tight])
    assert list(component.insts) == []
    assert component.get_polygons_points() == {}

    with pytest.raises(UnplacedError):
        gf.route(component, [placeable, too_tight], bends_and_straights)
    assert list(component.insts) == []

    def raises_after_placing(
        c: gf.Component, spines: list[Spine]
    ) -> list[Spine] | None:
        place_bends_at_corners(c, spines, bend)
        raise RuntimeError("the pass gave up")

    with pytest.raises(RuntimeError):
        gf.route(component, placeable, raises_after_placing)
    assert list(component.insts) == []

    # The same input, complete, places and records as usual.
    gf.route(component, placeable, bends_and_straights)
    assert len(list(component.insts)) > 0
    netlist = component.get_netlist()
    assert len(netlist["instances"]) == len(list(component.insts))
    assert netlist["nets"], "a complete route records its connectivity"


def test_an_atomic_run_copies_an_array_reference() -> None:
    """A materializer may place an array; the copy keeps its columns, rows and
    pitches, so the component is the same size it would be without the scratch."""
    _open_store()
    xs = gf.get_cross_section("strip")
    straight = gf.get_cell("gdsfactory.components.waveguides.straight.straight")
    spine = Spine([(0.0, 0.0), (40.0, 0.0)], xs, xs)

    def array_of_straights(c: gf.Component, spines: list[Spine]) -> list[Spine]:
        for _ in spines:
            c.add_ref(straight(length=8.0), 0, 0, columns=4, rows=1, column_pitch=10.0)
        return []

    direct = gf.Component("array_direct")
    array_of_straights(direct, [spine])
    atomic = gf.Component("array_atomic")
    place_all(atomic, array_of_straights, [spine])

    assert atomic.bbox == direct.bbox
    assert [inst.array for inst in atomic.insts] == [(4, 1, 10.0, 0.0)]


def test_an_atomic_run_copies_magnified_paths_names_and_links() -> None:
    """Rust-level atomic copy preserves magnification, paths, explicit instance
    names and explicit `link()` connectivity without losing geometry."""
    _open_store()
    xs = gf.get_cross_section("strip")
    straight = gf.get_cell("gdsfactory.components.waveguides.straight.straight")
    spine = Spine([(0.0, 0.0), (40.0, 0.0)], xs, xs)

    def rich_materializer(c: gf.Component, spines: list[Spine]) -> list[Spine]:
        for _ in spines:
            first = c.add_ref(straight(length=8.0), 0, 0, name="seg_a")
            second = c.add_ref(straight(length=8.0), 10, 0, mag=2.0, name="seg_b")
            c.add_path((2, 0), 0.5, [(0.0, 0.0), (40.0, 0.0)])
            link(c, first.ports["o2"], second.ports["o1"])
        return []

    direct = gf.Component("rich_direct")
    rich_materializer(direct, [spine])
    atomic = gf.Component("rich_atomic")
    routes = place_all(atomic, rich_materializer, [spine])

    assert len(routes) == 1
    assert isinstance(routes[0], gf.Route)
    assert routes[0].spine is spine
    assert atomic.bbox == direct.bbox
    assert [inst.explicit_name for inst in atomic.insts] == ["seg_a", "seg_b"]
    assert len(atomic.paths((2, 0))) == 1
    # Explicit link() survived the scratch copy even though seg_a.o2 (8, 0)
    # and seg_b.o1 (10, 0) do not geometrically coincide.
    nets = atomic.get_netlist()["nets"]
    assert any({"seg_a,o2", "seg_b,o1"} == {net["p1"], net["p2"]} for net in nets)


def test_a_failed_batch_leaves_no_connection_behind() -> None:
    """A spine of no length is a join, not geometry: a batch that fails must
    not leave that join recorded on a component with nothing in it."""
    _open_store()
    xs = gf.get_cross_section("strip")
    straight = gf.get_cell("gdsfactory.components.waveguides.straight.straight")
    bend = gf.get_component(
        "gdsfactory.components.bends.bend_euler.bend_euler",
        radius=10.0,
        cross_section=xs,
    )
    component = gf.Component("failed_batch")
    left = component << straight(length=5.0)
    right = component << straight(length=5.0)
    right.move((5.0, 0.0))
    other = component << straight(length=5.0)
    other.move((40.0, 40.0))
    coincident = Spine([(5.0, 0.0), (5.0, 0.0)], left.ports["o2"], right.ports["o1"])
    # Not a 90 degree corner: the bend pass refuses the batch.
    impossible = Spine(
        [(5.0, 0.0), (10.0, 0.0), (10.0, 3.0), (40.0, 40.0)],
        left.ports["o2"],
        other.ports["o1"],
    )

    with pytest.raises(ValueError):
        gf.route(
            component,
            [coincident, impossible],
            partial(place_bends_at_corners, bend=bend),
        )
    assert component.get_circuit().get("nets", []) == []

    # On its own, the join is the whole route and is recorded.
    gf.route(component, coincident, partial(place_bends_at_corners, bend=bend))
    assert len(component.get_circuit().get("nets", [])) >= 1
