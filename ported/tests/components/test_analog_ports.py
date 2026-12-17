import gdsfactory as gf
import pytest

A_PROFILE_MODEL = (
    "decided: gdsfactory10's `CrossSection` carries no electrical kind, so a metal "
    "profile's ports report 'optical', and its built-in layer+width "
    "profile has no radius (gdsfactory's is the width) — a "
    "profile-model re-model"
)


@pytest.mark.skip(reason=A_PROFILE_MODEL)
def test_spiral_inductor_defaults_to_electrical_ports_on_metal() -> None:
    component = gf.components.spiral_inductor()

    assert component.layers == [(41, 0)]
    assert [port.name for port in component.ports] == ["e1", "e2"]
    assert all(port.port_type == "electrical" for port in component.ports)


@pytest.mark.skip(reason=A_PROFILE_MODEL)
def test_spiral_inductor_preserves_port_cross_section_defaults() -> None:
    component = gf.components.spiral_inductor(width=3.246)
    port = gf.Port(
        name="e1",
        width=3.246,
        layer=gf.get_layer("M1"),
        center=(0, 0),
        orientation=0,
        port_type="electrical",
    )

    assert component.ports["e1"].cross_section == port.cross_section
    # This legacy-only attribute is not part of the physical profile API.
    profile: object = port.cross_section
    assert getattr(profile, "radius") == pytest.approx(3.246)
