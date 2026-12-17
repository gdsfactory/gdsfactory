"""A port's domain comes from its cross-section (issue 434).

A cross-section declares whether its ports are optical, electrical or
unspecified; a port takes that domain unless it sets its own. gdsfactory's
string `port_type` is a compatibility surface over the domain plus the port's
`info`.

"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import TypedDict, Unpack

import gdsfactory as gf
import pytest


class _PortOverrides(TypedDict, total=False):
    port_type: str
    domain: str
    info: dict[str, object]


def _cell(
    cross_section: gf.cross_section.CrossSectionSpec, **port: Unpack[_PortOverrides]
) -> gf.Component:
    c = gf.Component()
    c.add_port("o1", 0, 0, 180, cross_section, **port)
    return c


def test_a_port_takes_its_cross_section_domain() -> None:
    with pytest.warns(UserWarning, match="without `domain=`"):
        plain = gf.CrossSection("plain", [((1, 0), -0.25, 0.25)])
    assert plain.domain == "unspecified"

    with pytest.warns(UserWarning, match="without `domain=`"):
        helper_plain = gf.cross_section.cross_section(width=10.0, layer="M3")
    assert helper_plain.domain == "unspecified"

    # Explicitly opting into `domain="unspecified"` stays silent.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        explicit = gf.CrossSection(
            "plain", [((1, 0), -0.25, 0.25)], domain="unspecified"
        )
        helper_explicit = gf.cross_section.cross_section(
            width=10.0, layer="M3", domain="unspecified"
        )
    assert not caught
    assert explicit.domain == "unspecified"
    assert helper_explicit.domain == "unspecified"

    metal = gf.CrossSection("wire", [((49, 0), -1.0, 1.0)], domain="electrical")
    c = _cell(metal)
    assert c.ports["o1"].domain == "electrical"
    assert c.ports["o1"].port_type == "electrical"


def test_port_types_transfer_into_cross_section_domain() -> None:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        xs_single = gf.CrossSection(
            "wire", [((49, 0), -1.0, 1.0)], port_type="electrical"
        )
        xs_pair = gf.CrossSection(
            "wire", [((49, 0), -1.0, 1.0)], port_types=("electrical", "electrical")
        )
        helper_pair = gf.cross_section.cross_section(
            width=10.0, layer="M3", port_types=("electrical", "electrical")
        )
        helper_vertical = gf.cross_section.cross_section(
            width=0.5, layer="WG", port_types=("optical", "vertical_te")
        )
    assert not caught
    assert xs_single.domain == "electrical"
    assert xs_pair.domain == "electrical"
    assert helper_pair.domain == "electrical"
    assert helper_vertical.domain == "optical"

    # Legacy `Section.port_types` transfers into the cross-section's domain.
    sec = gf.Section(width=10.0, layer="M3", port_types=("electrical", "electrical"))
    with pytest.warns(UserWarning):
        xs_sec = gf.CrossSection(sections=(sec,))
    assert xs_sec.domain == "electrical"
    with pytest.warns(UserWarning):
        helper_sec = gf.cross_section.cross_section(width=None, sections=(sec,))
    assert helper_sec.domain == "electrical"

    # Mixed endpoints warn and fall back to unspecified.
    with pytest.warns(UserWarning, match="do not map to a single domain"):
        mixed = gf.CrossSection(
            "mixed", [((1, 0), -0.25, 0.25)], port_types=("optical", "electrical")
        )
    assert mixed.domain == "unspecified"


def test_a_project_cross_section_overrides_the_generic_domain() -> None:
    """A QPDK-style `cpw` that is optical, unlike the generic one."""
    from gdsfactory.component_functions.xsections import cpw

    generic = cpw()
    assert generic.domain == "electrical"
    project = gf.CrossSection("cpw", [((1, 0), -0.25, 0.25)], domain="optical")
    assert _cell(project).ports["o1"].domain == "optical"


def test_the_generic_metal_cross_sections_are_electrical() -> None:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for name in ("metal_routing", "metal1", "metal2", "metal3", "heater_metal"):
            assert gf.get_cross_section(name).domain == "electrical", name
        for name in ("strip", "rib", "nitride", "pn"):
            assert gf.get_cross_section(name).domain == "optical", name
    assert not caught


@pytest.mark.filterwarnings("ignore:Port type")
def test_changing_domain_or_cross_section_clears_stale_port_type() -> None:
    strip = gf.get_cross_section("strip")
    metal = gf.get_cross_section("metal_routing")
    c = _cell(strip, port_type="vertical_te")
    assert c.ports["o1"].domain == "optical"
    assert c.ports["o1"].port_type == "vertical_te"

    # Changing domain on an existing port clears the stale legacy port_type.
    c.set_port_domain("o1", "electrical")
    assert c.ports["o1"].domain == "electrical"
    assert c.ports["o1"].port_type == "electrical"

    # Re-adding a copied port onto a different cross-section clears stale port_type.
    src = _cell(strip, port_type="vertical_te")
    dst = gf.Component()
    dst.add_port("e1", port=src.ports["o1"], cross_section=metal)
    assert dst.ports["e1"].domain == "electrical"
    assert dst.ports["e1"].port_type == "electrical"


def test_a_port_overrides_its_domain() -> None:
    metal = gf.CrossSection("wire", [((49, 0), -1.0, 1.0)], domain="electrical")
    assert _cell(metal, domain="optical").ports["o1"].domain == "optical"
    assert _cell(metal, port_type="optical").ports["o1"].domain == "optical"


@pytest.mark.filterwarnings("ignore:Port type")
def test_a_legacy_port_type_is_kept_in_info() -> None:
    xs = gf.get_cross_section("strip")
    port = _cell(xs, port_type="vertical_te").ports["o1"]
    assert port.domain == "optical"
    assert port.port_type == "vertical_te"
    assert port.info["port_type"] == "vertical_te"
    placement = _cell(xs, port_type="placement").ports["o1"]
    assert placement.domain == "unspecified"
    assert placement.port_type == "placement"


def test_explicit_port_type_and_domain_round_trip(tmp_path: Path) -> None:
    c = gf.Component("sensor")
    with pytest.warns(UserWarning, match="Port type test"):
        c.add_port(
            "probe",
            center=(1, 2),
            orientation=45,
            width=0.8,
            layer=(3, 1),
            port_type="test",
            domain="optical",
            info={"label": "tip"},
        )
    probe = c["probe"]
    assert (probe.domain, probe.port_type) == ("optical", "test")
    for device in (
        gf.import_gds(c.write_gds(tmp_path / "sensor.gds")),
        gf.import_oas(c.write_oas(tmp_path / "sensor.oas")),
    ):
        port = device["probe"]
        assert (port.domain, port.port_type) == ("optical", "test")
        assert port.info["label"] == "tip"


def test_free_port_keeps_explicit_type_but_not_a_stale_copy() -> None:
    port = gf.Port(width=0.8, layer=(3, 1), port_type="test", domain="optical")
    assert (port.domain, port.port_type) == ("optical", "test")
    copied = gf.Port(port=port, domain="electrical")
    assert (copied.domain, copied.port_type) == ("electrical", "electrical")


def test_a_port_carries_info() -> None:
    xs = gf.get_cross_section("strip")
    c = _cell(xs, info={"mode": "te0"})
    assert c.ports["o1"].info["mode"] == "te0"
    c.set_port_info("o1", {"mode": "tm0"})
    assert c.ports["o1"].info["mode"] == "tm0"


def test_port_info_directs_edits_to_the_owner() -> None:
    import copy
    import json

    c = _cell(gf.get_cross_section("strip"), info={"modes": [{"name": "te0"}]})
    info = c.ports["o1"].info
    assert json.loads(json.dumps(info))["modes"] == [{"name": "te0"}]
    with pytest.raises(TypeError, match="set_port_info"):
        info["mode"] = "tm0"
    with pytest.raises(TypeError, match="set_port_info"):
        info.update(mode="tm0")
    with pytest.raises(TypeError, match="set_port_info"):
        del info["modes"]
    with pytest.raises(TypeError, match="set_port_info"):
        info["modes"].append({})
    with pytest.raises(TypeError, match="set_port_info"):
        info["modes"][0]["name"] = "tm0"

    updated = copy.deepcopy(info)
    updated["modes"][0]["name"] = "tm0"
    c.set_port_info("o1", updated)
    assert c.ports["o1"].info["modes"][0]["name"] == "tm0"
    assert info["modes"][0]["name"] == "te0"


def test_an_unknown_domain_is_refused() -> None:
    with pytest.raises(ValueError):
        gf.CrossSection("bad", [((1, 0), -0.25, 0.25)], domain="thermal")
