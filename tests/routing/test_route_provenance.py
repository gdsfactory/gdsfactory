"""Checked placement owns work by input slot, not by geometric proximity."""

import gdsfactory as gf
import pytest


def _span(x0: float, x1: float) -> gf.Spine:
    return gf.Spine([(x0, 0), (x1, 0)], "strip", "strip")


def _straights(c: gf.Component, work: list[gf.Spine]) -> list[gf.Spine]:
    return gf.materialize.place_straights(c, work, gf.c.straight)


@pytest.mark.parametrize("repeat", [False, True])
def test_one_owner_per_placement_even_at_a_shared_port(repeat: bool) -> None:
    first = _span(0, 20)
    second = first if repeat else _span(20, 50)
    c = gf.Component()
    c << gf.c.straight(length=1)
    a, b = gf.route(c, [first, second], _straights)
    assert a.spine is first and b.spine is second
    assert a.instances == (list(c.insts)[1],)
    assert b.instances == (list(c.insts)[2],)
    assert a.physical_length == 20
    assert b.physical_length == second.length


def test_mixed_polygon_and_cell_lengths() -> None:
    bend = gf.c.bend_euler(radius=10)
    spine = gf.Spine([(0, 0), (10, 0), (10, 40), (100, 40)], "strip", "strip")

    def mixed(c: gf.Component, work: list[gf.Spine]) -> list[gf.Spine]:
        runs = gf.materialize.place_bends_at_corners(c, work, bend)
        return gf.materialize.place_extrude(c, runs)

    a, b = gf.materialize.place_all(gf.Component(), mixed, [spine, _span(10, 40)])
    assert a.n_bend90 == 2
    assert a.physical_length == pytest.approx(100 + 2 * bend.info["length"])
    assert b.instances == ()
    assert b.physical_length == 30


def test_only_the_crossing_is_shared() -> None:
    crossing = gf.c.crossing()
    xs = crossing.ports["o1"].cross_section
    horizontal = gf.Spine([(-15, 0), (15, 0)], xs, xs)
    vertical = gf.Spine([(0, -20), (0, 20)], xs, xs)

    def cross(c: gf.Component, work: list[gf.Spine]) -> list[gf.Spine]:
        runs = gf.materialize.place_crossings(c, work, lambda angle: crossing)
        return _straights(c, runs)

    a, b = gf.route(gf.Component(), [horizontal, vertical], cross)
    assert len(a.instances) == len(b.instances) == 3
    assert len(set(a.instances) & set(b.instances)) == 1
    assert a.n_bend90 == b.n_bend90 == 0
    assert a.physical_length == pytest.approx(30, abs=0.001)
    assert b.physical_length == pytest.approx(40, abs=0.001)


def test_untracked_references_need_an_unambiguous_port_pair() -> None:
    def custom(c: gf.Component, work: list[gf.Spine]) -> None:
        for one in work:
            c.add_ref(gf.c.straight(length=one.length), *one.start.center)

    first = _span(0, 20)
    a, b = gf.route(gf.Component(), [first, _span(20, 50)], custom)
    assert [a.physical_length, b.physical_length] == [20, 30]
    for route in gf.route(gf.Component(), [first, first], custom):
        assert not route.instances
        assert route.physical_length is None


def test_polygon_taper_contributes_alongside_the_remaining_straight() -> None:
    wide = gf.cross_section.strip(width=1.0)
    one = gf.Spine([(0, 0), (40, 0)], "strip", wide)

    def taper(c: gf.Component, work: list[gf.Spine]) -> list[gf.Spine]:
        runs = gf.materialize.place_taper_polygon(c, work, lambda a, b: 10.0)
        return _straights(c, runs)

    (route,) = gf.route(gf.Component(), one, taper)
    assert len(route.instances) == 1
    assert route.instances[0].cell.info["length"] == 30
    assert route.physical_length == 40


def test_unmeasured_cell_has_no_physical_length() -> None:
    def custom(c: gf.Component, work: list[gf.Spine]) -> None:
        c.add_ref(gf.c.rectangle(size=(20, 1)))

    (route,) = gf.route(gf.Component(), _span(0, 20), custom)
    assert route.physical_length is None
    assert route.length == 20


def test_empty_declared_batch_is_still_atomic() -> None:
    @gf.materializer
    def broken(c: gf.Component, spines: list[gf.Spine]) -> None:
        c.add_ref(gf.c.straight())
        raise ValueError("unexpected input")

    c = gf.Component()
    with pytest.raises(ValueError, match="unexpected input"):
        broken(c, [])
    assert not list(c.insts)


def test_length_includes_instance_magnification() -> None:
    def scaled(c: gf.Component, work: list[gf.Spine]) -> None:
        c.add_ref(gf.c.straight(length=10), mag=2)

    (route,) = gf.route(gf.Component(), _span(0, 20), scaled)
    assert route.physical_length == 20


def test_invalid_link_cannot_leave_geometry_or_connectivity() -> None:
    c = gf.Component()
    a = c << gf.c.straight(length=5)
    b = c.add_ref(gf.c.straight(length=5), x=25)
    one = gf.Spine([(5, 0), (25, 0)], a.ports["o2"], b.ports["o1"])
    before = c.get_circuit()

    def invalid(target: gf.Component, work: list[gf.Spine]) -> None:
        ref = target << gf.c.straight(length=20)
        gf.materialize.link(target, one.start, one.end)
        gf.materialize.link(target, ref.ports["o2"], one.end)
        ref.flatten()

    with pytest.raises(gf.materialize.UnplacedError, match="removed instance"):
        gf.route(c, one, invalid)
    assert list(c.insts) == [a, b]
    assert c.get_circuit() == before


@pytest.mark.parametrize("explicit", [False, True])
def test_port_validation_precedes_commit(explicit: bool) -> None:
    c = gf.Component()
    existing = c << gf.c.straight(length=1)
    before = c.bbox
    spine = _span(0, 20)

    def invalid(target: gf.Component, work: list[gf.Spine]) -> None:
        target.add_ref(gf.c.straight(length=0.1, width=1), mag=4_000_000)
        if explicit:
            gf.materialize.link(target, work[0].start, work[0].end)

    with pytest.raises(ValueError, match="scaled profile"):
        gf.materialize.place_all(c, invalid, [spine])
    assert list(c.insts) == [existing]
    assert c.bbox == before
