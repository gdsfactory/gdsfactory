"""Transitions whose strips exist in only one of the two cross-sections."""

import re
import warnings
from typing import Literal, cast

import gdsfactory as gf
import gdsfactory.component_functions as cf
import pytest

WG, SLAB, N, WGN = (1, 0), (3, 0), (20, 0), (34, 0)
LENGTH = 10.0

# The slab and the core are in both, N only in the first.
WITH_N = gf.CrossSection("with_n", [(WG, -0.25, 0.25), (SLAB, -1.5, 1.5), (N, 1, 3)])
WITHOUT_N = gf.CrossSection("without_n", [(WG, -0.5, 0.5), (SLAB, -3, 3)])
WIDER = gf.CrossSection("wider", [(WG, -1, 1), (SLAB, -4, 4)])
SILICON = gf.CrossSection("silicon", [(WG, -0.25, 0.25)])
NITRIDE = gf.CrossSection("nitride", [(WGN, -0.5, 0.5)])
NITRIDE_ON_SILICON = gf.CrossSection("both", [(WGN, -0.5, 0.5), (WG, -0.2, 0.2)])


type Unpaired = Literal["drop", "tip", "error"] | None


def _draw(
    method: str,
    start: gf.CrossSection,
    end: gf.CrossSection,
    unpaired: Unpaired = None,
    tip_width: float | dict[str, float] | None = None,
    exclude_layers: tuple[str, ...] | None = None,
) -> gf.Component:
    """The same linear transition from the path function, or from the taper."""
    if method in ("cell", "function"):
        cells = gf.components if method == "cell" else cf
        return cells.taper_cross_section(
            start,
            end,
            length=LENGTH,
            linear=True,
            exclude_layers=exclude_layers,
            unpaired=unpaired,
            tip_width=tip_width,
        )
    if method == "path":
        transition = gf.path.transition(
            start, end, "linear", "linear", unpaired=unpaired, tip_width=tip_width
        )
    else:
        transition = gf.path.transition_asymmetric(
            start,
            end,
            "linear",
            "linear",
            "linear",
            "linear",
            unpaired=unpaired,
            tip_width=tip_width,
        )
    return gf.path.extrude_transition(gf.path.straight(LENGTH, npoints=11), transition)


def _span(c: gf.Component, layer: tuple[int, int], x: float) -> tuple[float, float]:
    """The bounds at `x` of the only strip on `layer`, as offsets of a profile,
    which count to the right of travel."""
    (polygon,) = c.polygons(layer)
    offsets = [-y for px, y in polygon if px == pytest.approx(x, abs=1e-3)]
    return min(offsets), max(offsets)


@pytest.fixture(params=["cell", "path", "asymmetric"])
def method(request: pytest.FixtureRequest) -> str:
    return request.param


def test_strip_of_the_first_profile_ends_in_a_tip(method: str) -> None:
    c = _draw(method, WITH_N, WITHOUT_N, unpaired="tip", tip_width=0.2)
    assert _span(c, N, 0) == pytest.approx((1, 3))
    assert _span(c, N, LENGTH) == pytest.approx((1.9, 2.1))
    assert c.area(N) == pytest.approx(LENGTH * (2 + 0.2) / 2)
    # The strips with a partner are those of the plain transition.
    plain = _draw(method, WITH_N, WITHOUT_N, unpaired="drop")
    for layer in (WG, SLAB):
        assert c.polygons(layer) == plain.polygons(layer)
    assert plain.area(N) == 0


def test_strip_of_the_second_profile_starts_from_a_tip(method: str) -> None:
    c = _draw(method, WITHOUT_N, WITH_N, unpaired="tip", tip_width={"N": 0.2})
    assert _span(c, N, 0) == pytest.approx((1.9, 2.1))
    assert _span(c, N, LENGTH) == pytest.approx((1, 3))


def test_cores_on_two_layers_both_get_tips(method: str) -> None:
    c = _draw(
        method, SILICON, NITRIDE, unpaired="tip", tip_width={"WG": 0.1, "WGN": 0.2}
    )
    assert _span(c, WG, 0) == pytest.approx((-0.25, 0.25))
    assert _span(c, WG, LENGTH) == pytest.approx((-0.05, 0.05))
    assert _span(c, WGN, 0) == pytest.approx((-0.1, 0.1))
    assert _span(c, WGN, LENGTH) == pytest.approx((-0.5, 0.5))
    assert [port.name for port in c.ports] == ["o1", "o2"]
    assert c["o1"].cross_section == SILICON
    assert c["o2"].cross_section == NITRIDE
    assert (c["o1"].x, c["o2"].x) == (0, LENGTH)


@pytest.mark.parametrize("flip", [False, True])
def test_core_goes_on_under_the_other_core(method: str, flip: bool) -> None:
    """Silicon that continues as an auxiliary band isn't pinched to two tips."""
    ends = [SILICON, NITRIDE_ON_SILICON]
    if flip:
        ends.reverse()
    c = _draw(method, *ends, unpaired="tip", tip_width=0.1)
    wide, narrow = (LENGTH, 0) if flip else (0, LENGTH)
    assert _span(c, WG, wide) == pytest.approx((-0.25, 0.25))
    assert _span(c, WG, narrow) == pytest.approx((-0.2, 0.2))
    assert c.area(WG) == pytest.approx(LENGTH * (0.5 + 0.4) / 2)
    assert c["o1"].layer == ends[0].layer
    assert c["o2"].layer == ends[1].layer
    assert len({port.name for port in c.ports}) == len(c.ports)


def test_zero_tip_width_is_a_point(method: str) -> None:
    c = _draw(method, WITH_N, WITHOUT_N, unpaired="tip", tip_width=0)
    assert _span(c, N, LENGTH) == pytest.approx((2, 2))
    assert c.area(N) == pytest.approx(LENGTH * 2 / 2)


def test_tips_follow_a_bend() -> None:
    bend = gf.path.euler(radius=20)
    transition = gf.path.transition(
        SILICON, NITRIDE, "linear", unpaired="tip", tip_width=0.1
    )
    c = bend.extrude_transition(transition)
    assert c.area(WG) == pytest.approx(bend.length() * (0.5 + 0.1) / 2, rel=1e-3)
    assert c.area(WGN) == pytest.approx(bend.length() * (1.0 + 0.1) / 2, rel=1e-3)
    assert c["o2"].center == pytest.approx(tuple(bend.points[-1]), abs=1e-3)
    assert c["o2"].orientation == 90


# The function and not the cell: a cell read back from the store doesn't warn again.
@pytest.mark.parametrize("method", ["function", "path", "asymmetric"])
def test_the_default_leaves_the_strip_out_with_a_warning(method: str) -> None:
    with pytest.warns(UserWarning, match=re.escape("[(20, 0)] of cross_section1")):
        c = _draw(method, WITH_N, WITHOUT_N)
    assert set(c.layers) == {WG, SLAB}


@pytest.mark.parametrize("method", ["function", "path", "asymmetric"])
@pytest.mark.parametrize("unpaired", [None, "drop", "tip", "error"])
def test_no_warning_when_nothing_is_left_out_unasked(
    method: str, unpaired: Unpaired
) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        c = _draw(method, WITHOUT_N, WIDER, unpaired=unpaired)
        d = _draw(method, WITH_N, WITHOUT_N, unpaired="drop")
    assert set(c.layers) == set(d.layers) == {WG, SLAB}


def test_error_names_the_strips(method: str) -> None:
    with pytest.raises(ValueError, match=re.escape("[(20, 0)] of cross_section2")):
        _draw(method, WITHOUT_N, WITH_N, unpaired="error")


@pytest.mark.parametrize(
    ("tip_width", "match"),
    [
        (None, "gives no width"),
        ({"WG": 0.1}, "gives no width"),
        (-0.1, "between 0 and"),
        (2.5, "between 0 and the 2 um of its strip"),
    ],
)
def test_wrong_tip_width(
    method: str, tip_width: float | dict[str, float] | None, match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        _draw(method, WITH_N, WITHOUT_N, unpaired="tip", tip_width=tip_width)


def test_wrong_mode(method: str) -> None:
    with pytest.raises(ValueError, match="unpaired must be"):
        _draw(method, WITH_N, WITHOUT_N, unpaired=cast(Unpaired, "taper"))


def test_no_common_layer_points_to_the_tips() -> None:
    with pytest.raises(ValueError, match="no common layers.*unpaired='tip'"):
        gf.path.transition(SILICON, NITRIDE)


def test_excluded_layers_get_no_tip() -> None:
    c = _draw(
        "cell",
        WITH_N,
        WITHOUT_N,
        exclude_layers=("N",),
        unpaired="tip",
        tip_width=0.1,
    )
    assert set(c.layers) == {WG, SLAB}


def test_ports_sit_at_the_full_end_of_a_strip() -> None:
    names = {"first": (WITH_N, WITHOUT_N), "second": (WITHOUT_N, WITH_N)}
    ports = {
        key: {
            port.name: (port.x, port.layer, port.width)
            for port in _draw("path", *ends, unpaired="tip", tip_width=0.1).ports
            if port.layer == N
        }
        for key, ends in names.items()
    }
    assert ports["first"] == {"o5": (0, N, 2)}
    assert ports["second"] == {"o6": (LENGTH, N, 2)}


def test_explicit_ports_name_both_cores() -> None:
    transition = gf.path.transition(SILICON, NITRIDE, unpaired="tip", tip_width=0.1)
    c = gf.path.straight(LENGTH).extrude_transition(
        transition, ports={0: ("si", "sin", "optical")}
    )
    assert {port.name: port.layer for port in c.ports} == {"si": WG, "sin": WGN}


def test_section_pairs_name_the_tips() -> None:
    """Bands that no pair names are skipped, and None is a tip."""
    transition = gf.path.transition(WITH_N, WITHOUT_N, "linear", tip_width=0.2)
    path = gf.path.straight(LENGTH)
    c = path.extrude_transition(transition, section_pairs=[(0, 0), (2, None)])
    assert set(c.layers) == {WG, N}
    assert c.area(N) == pytest.approx(LENGTH * (2 + 0.2) / 2)
    c = path.extrude_transition(transition, section_pairs=[(0, None), (None, 0)])
    assert c.area(WG) < LENGTH * (0.5 + 1.0) / 2
    with pytest.raises(ValueError, match="at one end at least"):
        path.extrude_transition(transition, section_pairs=[(None, None)])


def test_skipping_a_strip_skips_its_tip() -> None:
    transition = gf.path.transition(WITH_N, WITHOUT_N, unpaired="tip", tip_width=0.1)
    c = gf.path.straight(LENGTH).extrude_transition(transition, skip_transition=[1, 2])
    assert set(c.layers) == {WG}


def test_silicon_to_nitride_from_the_pdk_presets() -> None:
    c = gf.components.taper_cross_section(
        "strip", "nitride", length=20, unpaired="tip", tip_width=0.15
    )
    assert set(c.layers) == {WG, WGN}
    line = gf.Component()
    taper = line << c
    straight = line << gf.components.straight(length=5, cross_section="nitride")
    straight.connect("o1", taper["o2"])
    assert straight.xmin == pytest.approx(20)
