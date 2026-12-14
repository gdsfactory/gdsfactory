"""route_bundle honours allow_*_mismatch at both ends of a route (issue #4269)."""

from __future__ import annotations

import pytest

import gdsfactory as gf
from gdsfactory.routing.route_bundle import check_port_pairs


def _strip_to_metal() -> tuple[gf.Component, gf.Port, gf.Port]:
    c = gf.Component()
    wg = c << gf.components.straight(cross_section="strip")
    metal = c << gf.components.straight(cross_section="metal_routing")
    metal.movex(20)
    return c, wg.ports["o2"], metal.ports["e1"]


@pytest.mark.parametrize(
    "flag", ["allow_width_mismatch", "allow_layer_mismatch", "allow_type_mismatch"]
)
def test_mismatch_raises(flag: str) -> None:
    c, p1, p2 = _strip_to_metal()
    with pytest.raises(ValueError, match=flag):
        gf.routing.route_bundle(
            c,
            [p1],
            [p2],
            cross_section="strip",
            auto_taper=False,
            raise_on_error=True,
        )


def test_mismatch_warns_without_raise_on_error() -> None:
    c, p1, p2 = _strip_to_metal()
    with pytest.warns(UserWarning, match="Cannot route port 'o2' to port 'e1'"):
        gf.routing.route_bundle(
            c,
            [p1],
            [p2],
            cross_section="strip",
            auto_taper=False,
            raise_on_error=False,
        )
    error_layer = gf.get_layer(gf.CONF.layer_error_path)
    assert not c.dbbox(error_layer).empty()


def test_mismatch_allowed() -> None:
    c, p1, p2 = _strip_to_metal()
    gf.routing.route_bundle(
        c,
        [p1],
        [p2],
        cross_section="strip",
        auto_taper=False,
        allow_width_mismatch=True,
        allow_layer_mismatch=True,
        allow_type_mismatch=True,
        raise_on_error=True,
    )


def test_matching_ports_route() -> None:
    c = gf.Component()
    s1 = c << gf.components.straight()
    s2 = c << gf.components.straight()
    s2.move((100, 50))
    gf.routing.route_bundle(
        c,
        [s1.ports["o2"]],
        [s2.ports["o1"]],
        cross_section="strip",
        raise_on_error=True,
    )


def test_check_port_pairs_length_mismatch() -> None:
    """Unequal lists fail with the named length check, not a bare zip error."""
    wg = gf.components.straight(cross_section="strip")
    with pytest.raises(ValueError, match="must have the same length"):
        check_port_pairs([wg.ports["o2"], wg.ports["o2"]], [wg.ports["o1"]])


def test_check_port_pairs_sorted_bundle() -> None:
    """With sort_ports the pairs are unknown, so mixed bundles must not fail."""
    wg = gf.components.straight(cross_section="strip")
    metal = gf.components.straight(cross_section="metal_routing")
    ports1 = [wg.ports["o2"], metal.ports["e2"]]
    ports2 = [metal.ports["e1"], wg.ports["o1"]]
    check_port_pairs(ports1, ports2, sort_ports=True)
    with pytest.raises(ValueError, match="allow_layer_mismatch"):
        check_port_pairs(ports1, ports2, sort_ports=False)
    with pytest.raises(ValueError, match="allow_layer_mismatch"):
        check_port_pairs(ports1, [metal.ports["e1"]] * 2, sort_ports=True)


def test_check_port_pairs_pdk_without_layer_names(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A PDK without layer names compares layers and labels them layer/datatype."""
    wg = gf.components.straight(cross_section="strip")
    metal = gf.components.straight(cross_section="metal_routing")
    monkeypatch.setattr(gf.get_active_pdk(), "layers", None)
    check_port_pairs([wg.ports["o2"]], [wg.ports["o1"]])
    with pytest.raises(ValueError, match=r"layer '[^']*1/0[^']*' != '[^']*49/0[^']*'"):
        check_port_pairs(
            [wg.ports["o2"]],
            [metal.ports["e1"]],
            allow_width_mismatch=True,
            allow_type_mismatch=True,
        )
