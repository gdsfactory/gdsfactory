"""Arm defaults should respect the horizontal factory's signature (#4964)."""

from functools import partial

import gdsfactory as gf
import pytest


@gf.cell
def heater_fixed_profile(length: float = 200.0) -> gf.Component:
    return gf.c.straight_heater_metal(length=length, cross_section="strip")


@gf.cell
def fixed_phase_shifter() -> gf.Component:
    return gf.c.straight(length=200)


@pytest.mark.parametrize(
    ("arm", "length", "expected"),
    [
        ("straight_x_top", 150.0, 150.0),
        ("straight_x_bot", 150.0, 150.0),
        ("straight_x_top", None, 200.0),
        ("straight_x_bot", None, 10.0),
    ],
)
def test_fixed_profile_heater(arm: str, length: float | None, expected: float) -> None:
    c = gf.c.mzi(delta_length=0, length_x=length, **{arm: heater_fixed_profile})
    heater = next(i for i in c.insts if i.cell.function_name == "heater_fixed_profile")
    assert abs(heater["o2"].x - heater["o1"].x) == pytest.approx(expected)
    assert len([p for p in c.ports if p.port_type == "electrical"]) == 8
    assert c.stale_circuit_nets() == []
    assert len(c.get_polygons(merge=True)[gf.get_layer_tuple("WG")]) == 1
    # Both arms must reach the combiner. One connected polygon alone
    # would also pass with a gap in one arm.
    combiner = max(
        (i for i in c.insts if i.cell.function_name == "mmi1x2"), key=lambda i: i.x
    )
    assert {
        t["Port"]["port"]
        for net in c.get_circuit()["nets"]
        for t in net["terminals"]
        if "Port" in t and t["Port"]["instance"] == combiner.name
    } == {"o1", "o2", "o3"}


def test_fixed_length_arm() -> None:
    c = gf.c.mzi(delta_length=0, length_x=200, straight_x_top=fixed_phase_shifter)
    assert len(c.get_polygons(merge=True)[gf.get_layer_tuple("WG")]) == 1
    with pytest.raises(ValueError, match="fixed MZI arm"):
        gf.c.mzi(delta_length=0, length_x=100, straight_x_bot=fixed_phase_shifter)


def test_default_arm_keeps_cross_section_override() -> None:
    c = gf.c.mzi(length_x=100, cross_section_x_top="rib")
    assert gf.get_layer_tuple("SLAB90") in c.get_polygons()


def test_inferred_span_uses_the_bound_arm_settings() -> None:
    for spec, span in (
        (partial(heater_fixed_profile, length=80), 80),
        ({"component": heater_fixed_profile, "settings": {"length": 90}}, 90),
        (heater_fixed_profile(length=100), 100),
    ):
        c = gf.c.mzi(length_x=None, straight_x_top=spec)
        assert c.xsize == pytest.approx(gf.c.mzi(length_x=span).xsize)


def test_arm_accepting_extra_keywords_receives_both_defaults() -> None:
    from gdsfactory.component_functions.mzis.mzi import mzi

    def arm(**kwargs: object) -> gf.Component:
        assert kwargs["length"] == 100
        assert kwargs["cross_section"] == "rib"
        return gf.c.straight(length=100, cross_section="rib")

    mzi(length_x=100, straight_x_top=arm, cross_section_x_top="rib")


def test_opaque_arm_errors_are_not_retried(monkeypatch: pytest.MonkeyPatch) -> None:
    from gdsfactory.component_functions.mzis.mzi import mzi

    calls = []

    def arm(length: float, cross_section: gf.CrossSection) -> gf.Component:
        calls.append(length)
        raise TypeError("error inside the arm")

    # An invalid signature makes inspect.signature raise TypeError.
    monkeypatch.setattr(arm, "__signature__", object(), raising=False)
    with pytest.raises(TypeError, match="error inside the arm"):
        mzi(length_x=90, straight_x_bot=arm)
    assert calls == [90]
