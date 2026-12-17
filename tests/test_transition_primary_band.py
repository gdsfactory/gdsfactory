"""Transition pairing respects every designated core, regardless of position."""

import gdsfactory as gf
import pytest


def _stack(*, first: bool, width: float = 0.5) -> gf.CrossSection:
    bands = [((72, 1), -2.0, 2.0), ((1, 0), -width / 2, width / 2)]
    if first:
        bands.reverse()
    return gf.CrossSection(
        "stack", bands, core_bands=(0 if first else 1,), domain="optical"
    )


@pytest.mark.parametrize("path", [False, True])
@pytest.mark.parametrize("first", [False, True])
def test_transition_pairs_the_two_cores(path: bool, first: bool) -> None:
    start = _stack(first=first)
    end = _stack(first=not first, width=1.0)
    if path:
        c = gf.path.extrude_transition(
            gf.path.straight(length=10),
            gf.path.transition(start, end, width_type="linear"),
        )
    else:
        c = gf.c.taper_cross_section(
            cross_section1=start, cross_section2=end, length=10, linear=True
        )
    assert c.area((1, 0)) == pytest.approx(7.5)
    assert c.area((72, 1)) == pytest.approx(40)
    assert c["o1"].layer == c["o2"].layer == (1, 0)
    assert c["o1"].width == 0.5
    assert c["o2"].width == 1.0


def test_excluding_a_leading_auxiliary_band_keeps_the_core() -> None:
    c = gf.c.taper_cross_section(
        cross_section1=_stack(first=False),
        cross_section2=_stack(first=False),
        length=10,
        exclude_layers=((72, 1),),
    )
    assert c.area((72, 1)) == 0
    assert c.area((1, 0)) == 5
    assert c["o2"].width == 0.5


def test_explicit_transition_indices_are_original_band_indices() -> None:
    c = gf.path.extrude_transition(
        gf.path.straight(length=10),
        gf.path.transition(_stack(first=False), _stack(first=True)),
        section_pairs=[(0, 1)],
        ports={0: ("a", "b", "optical")},
    )
    assert c.area((1, 0)) == 0
    assert c.area((72, 1)) == pytest.approx(40)
    assert c["a"].layer == c["b"].layer == (72, 1)


@pytest.mark.parametrize("path", [False, True])
def test_same_layer_rail_cannot_trade_places_with_an_auxiliary(path: bool) -> None:
    left = ((1, 0), -0.5, -0.3)
    right = ((1, 0), 0.3, 0.5)
    guard = ((1, 0), 1.3, 1.5)
    start = gf.CrossSection("in", [left, guard, right], core_bands=(0, 2))
    end = gf.CrossSection("out", [left, right, guard], core_bands=(0, 1))
    if path:
        c = gf.path.extrude_transition(
            gf.path.straight(length=10), gf.path.transition(start, end)
        )
        # Port names enumerate cores first. The guard is last even though it
        # was declared between the cores at the start.
        for i, y in enumerate((0.4, -0.4, -1.4)):
            assert c[f"o{2 * i + 1}"].y == pytest.approx(y)
            assert c[f"o{2 * i + 2}"].y == pytest.approx(y)
    else:
        c = gf.c.taper_cross_section(
            cross_section1=start, cross_section2=end, length=10, linear=True
        )
        assert c["o1"].cross_section == start
        assert c["o2"].cross_section == end
    # Three parallel 200 nm strips, not two crossing tapers and a strip.
    assert c.area((1, 0)) == pytest.approx(6)
    assert sorted(({y for _, y in poly} for poly in c.polygons((1, 0))), key=min) == [
        {-1.5, -1.3},
        {-0.5, -0.3},
        {0.3, 0.5},
    ]


def test_unmatched_core_cannot_consume_an_auxiliary() -> None:
    bands = [((1, 0), -0.2, 0.2), ((1, 0), 1, 2), ((1, 0), 3, 4)]
    start = gf.CrossSection("in", bands, core_bands=(0, 1))
    end = gf.CrossSection("out", [bands[0], bands[2]])
    c = gf.path.extrude_transition(
        gf.path.straight(length=10), gf.path.transition(start, end)
    )
    assert {p.name for p in c.ports} == {"o1", "o2", "o5", "o6"}
    assert c["o5"].y == c["o6"].y == -3.5


def test_doped_meander_measures_and_connects_the_same_core() -> None:
    first = gf.c.straight_heater_meander_doped(cross_section=_stack(first=True))
    last = gf.c.straight_heater_meander_doped(cross_section=_stack(first=False))
    assert last["o2"].center == first["o2"].center
    assert last.area((1, 0)) == pytest.approx(first.area((1, 0)))
