from __future__ import annotations

import warnings
from typing import Any

import pytest

import gdsfactory as gf
from gdsfactory.typings import LayerSpec


def test_path_transition_class() -> None:
    P = gf.path.straight(length=10, npoints=101)

    s0 = ((1, 0), -0.5, 0.5)
    s1 = ((3, 0), -1.5, 1.5)
    X1 = gf.cross_section.strip(width=None, sections=(s0, s1))
    X2 = gf.cross_section.strip(width=None, sections=(s0,))

    T = gf.path.transition(X1, X2)
    with pytest.warns(UserWarning, match=r"no partner.*\(3, 0\)"):
        c = gf.path.extrude_transition(P, T)
    assert c


def test_path_transition_asymmetric_class() -> None:
    P = gf.path.straight(length=10, npoints=101)

    s0 = ((1, 0), -0.5, 0.5)
    s1 = ((3, 0), -1.5, 1.5)
    X1 = gf.cross_section.strip(width=None, sections=(s0, s1))
    X2 = gf.cross_section.strip(width=None, sections=(s0,))

    T = gf.path.transition_asymmetric(X1, X2)
    with pytest.warns(UserWarning, match=r"no partner.*\(3, 0\)"):
        c = gf.path.extrude_transition(P, T)
    assert c


def test_path_transition_function() -> None:
    P = gf.path.straight(length=10, npoints=101)
    X1 = gf.cross_section.strip(width=1)
    X2 = gf.cross_section.strip(width=3)
    T = gf.path.transition(X1, X2)
    P = gf.path.straight(length=10, npoints=101)
    c = gf.path.extrude_transition(P, T)
    assert c


def test_path_transition_asymmetric_function() -> None:
    P = gf.path.straight(length=10, npoints=101)
    X1 = gf.cross_section.strip(width=1)
    X2 = gf.cross_section.strip(width=3)
    T = gf.path.transition_asymmetric(X1, X2)
    P = gf.path.straight(length=10, npoints=101)
    c = gf.path.extrude_transition(P, T)
    assert c


def test_transition_ports() -> None:
    width1 = 0.5
    width2 = 1.0
    x1 = gf.cross_section.strip(width=width1)
    x2 = gf.cross_section.strip(width=width2)
    xt = gf.path.transition(cross_section1=x1, cross_section2=x2, width_type="linear")
    path = gf.path.straight(length=5)
    c = gf.path.extrude_transition(path, xt)

    assert c.ports["o1"].width == width1, c.ports["o1"].width
    assert c.ports["o2"].width == width2, c.ports["o2"].width

    assert c.ports["o1"].width == width1, c.ports["o1"].width
    assert c.ports["o2"].width == width2, c.ports["o2"].width


def test_transition_asymmetric_ports() -> None:
    width1 = 0.5
    width2 = 1.0
    x1 = gf.cross_section.strip(width=width1)
    x2 = gf.cross_section.strip(width=width2)
    xt = gf.path.transition_asymmetric(
        cross_section1=x1, cross_section2=x2, width_type1="linear"
    )
    path = gf.path.straight(length=5, npoints=10)
    c = gf.path.extrude_transition(path, xt)

    assert c.ports["o1"].width == width1, c.ports["o1"].width
    assert c.ports["o2"].width == width2, c.ports["o2"].width

    assert c.ports["o1"].width == width1, c.ports["o1"].width
    assert c.ports["o2"].width == width2, c.ports["o2"].width


def test_taper_cross_section_round_tripped_layer_spec() -> None:
    xs1 = gf.cross_section.strip(width=0.5)
    xs2 = gf.cross_section.strip(width=1.0)

    t1 = gf.components.taper_cross_section(xs1, xs2, length=10, linear=True)
    xs1_rt = gf.get_cross_section(t1.ports["o1"].cross_section)
    assert xs1_rt.get_sections()[0].layer == xs1.get_sections()[0].layer

    t2 = gf.components.taper_cross_section(xs1_rt, xs2, length=10, linear=True)
    assert any(t2.get_polygons(merge=False).values())


def _xs_with_n() -> gf.CrossSection:
    return gf.cross_section.cross_section(
        width=0.5, layer="WG", sections=(("SLAB90", -1.5, 1.5), ("N", -1.0, 1.0))
    )


def _xs_without_n() -> gf.CrossSection:
    return gf.cross_section.cross_section(
        width=1.0, layer="WG", sections=(("SLAB90", -3.0, 3.0),)
    )


def _region(c: Any, layer: LayerSpec) -> gf.kdb.Region:
    return gf.kdb.Region(c.begin_shapes_rec(gf.get_layer(layer)))


def _width_at(c: Any, layer: LayerSpec, x: float) -> float:
    """Width of ``layer`` along y in a thin slice at ``x``."""
    dbu = c.kcl.dbu
    box = gf.kdb.Box(
        round((x - 0.001) / dbu), -(10**6), round((x + 0.001) / dbu), 10**6
    )
    return float(_region(c, layer).__and__(gf.kdb.Region(box)).bbox().height() * dbu)


def test_transition_drop_unpaired_warns() -> None:
    p = gf.path.straight(length=10, npoints=2)
    t = gf.path.transition(_xs_with_n(), _xs_without_n(), width_type="linear")
    with pytest.warns(UserWarning, match=r"no partner.*N \(20, 0\)"):
        c = gf.path.extrude_transition(p, t)
    assert _region(c, "N").is_empty()


@pytest.mark.parametrize("explicit", ["skip_transition", "section_pairs"])
def test_transition_drop_explicit_is_silent(explicit: str) -> None:
    p = gf.path.straight(length=10, npoints=2)
    xs1 = _xs_with_n()
    t = gf.path.transition(xs1, _xs_without_n(), width_type="linear")
    layers = [gf.get_layer(s.layer) for s in xs1.get_sections()]
    n, slab = layers.index(gf.get_layer("N")), layers.index(gf.get_layer("SLAB90"))
    kwargs = (
        {"skip_transition": [n]}
        if explicit == "skip_transition"
        else {"section_pairs": [(0, 0), (slab, 1)]}
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        c = gf.path.extrude_transition(p, t, **kwargs)
    assert _region(c, "N").is_empty()


def test_transition_different_main_layers_drop_is_silent() -> None:
    """Main strips on different (intent) layers keep the legacy behaviour."""
    cs1 = gf.cross_section.strip(width=1, layer=(1, 0), sections=(("WGCLAD", -1, 1),))
    cs2 = gf.cross_section.strip(width=1, layer=(2, 0), sections=(("WGCLAD", -2, 2),))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        c = gf.path.extrude_transition(
            gf.path.straight(length=10), gf.path.transition(cs1, cs2)
        )
    assert c.ports["o1"].layer == gf.get_layer((1, 0))
    assert c.ports["o2"].layer == gf.get_layer((2, 0))


def test_transition_tip_from_cross_section1() -> None:
    length, tip = 10, 0.15
    c = gf.components.taper_cross_section(
        _xs_with_n(),
        _xs_without_n(),
        length=length,
        linear=True,
        npoints=2,
        unpaired="tip",
        tip_width=tip,
    )
    assert _width_at(c, "N", 0.01) == pytest.approx(2.0, abs=0.01)
    assert _width_at(c, "N", length - 0.01) == pytest.approx(tip, abs=0.01)
    assert c.area("N") == pytest.approx((2.0 + tip) / 2 * length, abs=1e-3)
    assert c.ports["o1"].width == 0.5
    assert c.ports["o2"].width == 1.0
    assert {gf.get_layer_tuple(layer) for layer in c.layers} == {
        (1, 0),
        (3, 0),
        (20, 0),
    }


@pytest.mark.parametrize("tip_width", [{"N": 0.2}, {(20, 0): 0.2}])
def test_transition_tip_from_cross_section2(tip_width: dict[LayerSpec, float]) -> None:
    length = 10
    t = gf.path.transition(
        _xs_without_n(),
        _xs_with_n(),
        width_type="linear",
        offset_type="linear",
        unpaired="tip",
        tip_width=tip_width,
    )
    c = gf.path.extrude_transition(gf.path.straight(length=length, npoints=2), t)
    assert _width_at(c, "N", 0.01) == pytest.approx(0.2, abs=0.01)
    assert _width_at(c, "N", length - 0.01) == pytest.approx(2.0, abs=0.01)
    area = _region(c, "N").area() * c.kcl.dbu**2
    assert area == pytest.approx((2.0 + 0.2) / 2 * length, abs=1e-3)


def test_taper_cross_section_tip_width_by_layer_name() -> None:
    c = gf.components.taper_cross_section(
        _xs_without_n(),
        _xs_with_n(),
        length=10,
        linear=True,
        npoints=2,
        unpaired="tip",
        tip_width={"N": 0.2},
    )
    assert c.area("N") == pytest.approx((2.0 + 0.2) / 2 * 10, abs=1e-3)


def test_transition_tip_zero_width_is_a_point() -> None:
    c = gf.components.taper_cross_section(
        _xs_with_n(),
        _xs_without_n(),
        length=10,
        linear=True,
        npoints=2,
        unpaired="tip",
        tip_width=0,
    )
    assert c.area("N") == pytest.approx(10.0, abs=1e-3)


def test_transition_tip_exclude_layers() -> None:
    c = gf.components.taper_cross_section(
        _xs_without_n(),
        _xs_with_n(),
        length=10,
        unpaired="tip",
        tip_width=0.15,
        exclude_layers=["N"],
    )
    assert _region(c, "N").is_empty()


def test_transition_strip_to_nitride_matches_taper_sc_nc() -> None:
    """Different main layers: silicon ends in a tip, nitride starts from a tip."""
    c = gf.components.taper_cross_section(
        "strip",
        "nitride",
        length=20,
        linear=True,
        npoints=2,
        unpaired="tip",
        tip_width=0.15,
    )
    ref = gf.components.taper_sc_nc(width1=0.5, width2=1.0, length=20)
    for layer in ("WG", "WGN"):
        assert (_region(c, layer) ^ _region(ref, layer)).is_empty(), layer

    o1, o2 = c.ports["o1"], c.ports["o2"]
    assert (o1.layer, o1.width, o1.orientation) == (gf.get_layer("WG"), 0.5, 180)
    assert (o2.layer, o2.width, o2.orientation) == (gf.get_layer("WGN"), 1.0, 0)
    assert gf.get_cross_section(o2.cross_section).get_sections()[0].layer == (
        gf.get_cross_section("nitride").get_sections()[0].layer
    )


def test_transition_asymmetric_tip() -> None:
    t = gf.path.transition_asymmetric(
        "strip", "nitride", width_type1="linear", unpaired="tip", tip_width=0.15
    )
    c = gf.path.extrude_transition(gf.path.straight(length=20, npoints=2), t)
    assert not _region(c, "WG").is_empty()
    assert not _region(c, "WGN").is_empty()
    assert {p.name for p in c.ports} == {"o1", "o2"}


def test_transition_tip_along_bend() -> None:
    p = gf.path.euler(radius=10, angle=90, npoints=200)
    t = gf.path.transition(
        _xs_with_n(), _xs_without_n(), unpaired="tip", tip_width=0.15
    )
    c = gf.path.extrude_transition(p, t)
    n = _region(c, "N")
    assert n.count() == 1
    assert n.merged().count() == 1
    assert {p.name for p in c.ports} == {"o1", "o2"}


def test_transition_unpaired_error() -> None:
    t = gf.path.transition(_xs_with_n(), _xs_without_n(), unpaired="error")
    with pytest.raises(ValueError, match=r"no partner.*N \(20, 0\)"):
        gf.path.extrude_transition(gf.path.straight(length=10), t)


def test_transition_no_common_layers_suggests_tip() -> None:
    with pytest.raises(ValueError, match="unpaired='tip'"):
        gf.path.transition("strip", "nitride")


@pytest.mark.parametrize(
    ("tip_width", "match"),
    [(None, "requires tip_width"), (-0.1, ">= 0")],
)
def test_transition_tip_width_validation(tip_width: float | None, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        gf.path.transition("strip", "nitride", unpaired="tip", tip_width=tip_width)


def test_transition_tip_width_missing_layer() -> None:
    t = gf.path.transition(
        _xs_with_n(), _xs_without_n(), unpaired="tip", tip_width={"SLAB90": 0.1}
    )
    with pytest.raises(ValueError, match=r"no entry for unpaired layer N"):
        gf.path.extrude_transition(gf.path.straight(length=10), t)


def test_transition_unpaired_invalid_mode() -> None:
    with pytest.raises(ValueError, match="unpaired must be"):
        gf.path.transition("strip", "strip", unpaired="taper")  # type: ignore[arg-type]


@pytest.mark.parametrize("unpaired", ["drop", "error"])
def test_transition_tip_width_validated_in_every_mode(unpaired: str) -> None:
    with pytest.raises(ValueError, match=">= 0"):
        gf.path.transition("strip", "strip", unpaired=unpaired, tip_width=-1)  # type: ignore[arg-type]


def _xs_main_and_slab(main: LayerSpec, width: float, slab: float) -> Any:
    return gf.cross_section.strip(
        width=None,
        sections=(
            (gf.get_layer(main), -width / 2, width / 2),
            (gf.get_layer("SLAB90"), -slab / 2, slab / 2),
        ),
    )


def test_transition_drop_exclude_second_main_layer_keeps_ports() -> None:
    """Excluding only the second main layer must not drop the main pair's ports."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        c = gf.components.taper_cross_section(
            _xs_main_and_slab("WG", 0.5, 4),
            _xs_main_and_slab("WGN", 1.0, 6),
            exclude_layers=["WGN"],
        )
    assert {p.name for p in c.ports} == {"o1", "o2"}
    assert c.ports["o1"].width == 0.5
    assert c.ports["o2"].width == 1.0
    assert not _region(c, "SLAB90").is_empty()
    assert _region(c, "WGN").is_empty()


def test_transition_tip_explicit_settings_keyed_by_cross_section1() -> None:
    """Explicit hidden/simplify/ports only address the first cross section."""
    x1 = _xs_main_and_slab("WG", 0.5, 3)
    x2 = _xs_main_and_slab("WGN", 1.0, 3)
    t = gf.path.transition(x1, x2, unpaired="tip", tip_width=0.1)
    p = gf.path.straight(length=10)

    c = gf.path.extrude_transition(p, t, hidden=[0])
    assert _region(c, "WG").is_empty()
    assert not _region(c, "WGN").is_empty()

    c = gf.path.extrude_transition(p, t, hidden=[1])
    assert _region(c, "SLAB90").is_empty()
    assert not _region(c, "WGN").is_empty()

    # without explicit ports, the x2-only main strip keeps its own end port
    c = gf.path.extrude_transition(p, t)
    assert {p.name for p in c.ports} == {"o1", "o2"}
    assert c.ports["o2"].layer == gf.get_layer("WGN")


def test_transition_tip_explicit_ports_name_both_main_strips() -> None:
    """Entry 0 names both main strips, even when they are on different layers."""
    t = gf.path.transition(
        _xs_main_and_slab("WG", 0.5, 3),
        _xs_main_and_slab("WGN", 1.0, 3),
        unpaired="tip",
        tip_width=0.1,
    )
    p = gf.path.straight(length=10)

    c = gf.path.extrude_transition(p, t, ports={0: ("a", "b", "optical")})
    assert {p.name for p in c.ports} == {"a", "b"}
    assert c.ports["a"].layer == gf.get_layer("WG")
    assert c.ports["b"].layer == gf.get_layer("WGN")
    assert c.ports["b"].width == 1.0

    c = gf.path.extrude_transition(p, t, ports={0: ("in", None, "optical")})
    assert {p.name for p in c.ports} == {"in"}

    c = gf.path.extrude_transition(p, t, ports={})
    assert not list(c.ports)


def _num_points(c: Any, layer: LayerSpec) -> int:
    return sum(polygon.num_points() for polygon in _region(c, layer).each())


def test_transition_tip_scalar_simplify_applies_to_every_strip() -> None:
    t = gf.path.transition(
        _xs_main_and_slab("WG", 0.5, 3),
        _xs_main_and_slab("WGN", 1.0, 3),
        unpaired="tip",
        tip_width=0.1,
    )
    p = gf.path.arc(radius=10, npoints=400)

    c = gf.path.extrude_transition(p, t)
    assert _num_points(c, "WGN") == 800

    c = gf.path.extrude_transition(p, t, simplify=0.2)
    assert _num_points(c, "WG") < 50
    assert _num_points(c, "WGN") < 50

    # a dict is keyed by the first cross section only
    c = gf.path.extrude_transition(p, t, simplify={0: 0.2})
    assert _num_points(c, "WG") < 50
    assert _num_points(c, "WGN") == 800


def test_transition_tip_explicit_ports_name_both_ends_of_a_pair() -> None:
    x1 = gf.cross_section.strip(width=0.5)
    x2 = gf.cross_section.strip(width=1.0)
    t = gf.path.transition(x1, x2, unpaired="tip", tip_width=0.1)
    c = gf.path.extrude_transition(
        gf.path.straight(length=10), t, ports={0: ("in", "out", "optical")}
    )
    assert {p.name for p in c.ports} == {"in", "out"}
    assert c.ports["in"].width == 0.5
    assert c.ports["out"].width == 1.0
