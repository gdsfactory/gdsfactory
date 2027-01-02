"""Opt-in port compatibility check for `route_bundle` and `route_bundle_electrical` (issue #4269)."""

from __future__ import annotations

import gdsfactory as gf
import pytest
from gdsfactory.routing.route_bundle import (
    check_port_pairs,
    route_bundle,
    route_bundle_electrical,
)


def _strip_to_metal() -> tuple[gf.Component, gf.Port, gf.Port]:
    c = gf.Component()
    wg = c << gf.components.straight(cross_section="strip")
    metal = c << gf.components.straight(cross_section="metal_routing")
    metal.movex(20)
    return c, wg.ports["o2"], metal.ports["o1"]


def test_default_route_bundle_allows_mismatched_ports() -> None:
    """gdsfactory10 pairs ports by geometry unless check_port_compatibility=True."""
    c, p1, p2 = _strip_to_metal()
    routes = route_bundle_electrical(
        c,
        [p1],
        [p2],
        cross_section={"cross_section": "strip", "settings": {"width": 2.0}},
    )
    assert len(routes) == 1


def test_opt_in_check_reports_all_mismatches_and_leaves_component_unchanged() -> None:
    c, p1, p2 = _strip_to_metal()
    with pytest.raises(ValueError, match="Cannot route port 'o2' to port 'o1'") as exc:
        route_bundle(
            c,
            [p1],
            [p2],
            cross_section={"cross_section": "strip", "settings": {"width": 2.0}},
            check_port_compatibility=True,
        )
    msg = str(exc.value)
    assert "width" in msg
    assert "layer" in msg
    assert "port_type" in msg
    assert "check_port_compatibility" in msg
    assert "allow_width_mismatch" not in msg
    assert "allow_layer_mismatch" not in msg
    assert "allow_type_mismatch" not in msg
    assert len(c.insts) == 2


def test_opt_in_check_width_mismatch() -> None:
    c = gf.Component()
    s1 = c << gf.components.straight(cross_section="strip", width=0.5)
    s2 = c << gf.components.straight(cross_section="strip", width=1.0)
    s2.movex(30)
    with pytest.raises(ValueError, match=r"width 0\.5 != 1\.0") as exc:
        route_bundle(
            c,
            [s1.ports["o2"]],
            [s2.ports["o1"]],
            cross_section="strip",
            auto_taper=False,
            check_port_compatibility=True,
        )
    msg = str(exc.value)
    assert "check_port_compatibility" in msg
    assert "allow_width_mismatch" not in msg
    assert len(c.insts) == 2


def test_check_uses_planned_optical_taper_ends() -> None:
    c = gf.Component()
    a = c << gf.components.straight(width=1)
    b = c << gf.components.straight(width=2)
    b.movex(100)
    routes = route_bundle(
        c,
        [a.ports["o2"]],
        [b.ports["o1"]],
        cross_section="strip",
        check_port_compatibility=True,
    )
    assert len(routes) == 1
    assert len([inst for inst in c.insts if inst.name.startswith("taper")]) == 2


def test_opt_in_check_layer_mismatch() -> None:
    c = gf.Component()
    xs1 = gf.cross_section.cross_section(width=0.5, layer=(1, 0), domain="optical")
    xs2 = gf.cross_section.cross_section(width=0.5, layer=(2, 0), domain="optical")
    s1 = c << gf.components.straight(cross_section=xs1)
    s2 = c << gf.components.straight(cross_section=xs2)
    s2.movex(30)
    with pytest.raises(ValueError, match="layer") as exc:
        route_bundle(
            c,
            [s1.ports["o2"]],
            [s2.ports["o1"]],
            cross_section=xs1,
            check_port_compatibility=True,
        )
    msg = str(exc.value)
    assert "check_port_compatibility" in msg
    assert "allow_layer_mismatch" not in msg
    assert len(c.insts) == 2


def test_opt_in_check_type_mismatch() -> None:
    c = gf.Component()
    xs_opt = gf.cross_section.cross_section(
        width=0.5, layer=(1, 0), port_types=("optical", "optical")
    )
    xs_elec = gf.cross_section.cross_section(
        width=0.5, layer=(1, 0), port_types=("electrical", "electrical")
    )
    s1 = c << gf.components.straight(cross_section=xs_opt)
    s2 = c << gf.components.straight(cross_section=xs_elec)
    s2.movex(30)
    with pytest.raises(ValueError, match="port_type 'optical' != 'electrical'") as exc:
        route_bundle(
            c,
            [s1.ports["o2"]],
            [s2.ports["o1"]],
            cross_section=xs_opt,
            check_port_compatibility=True,
        )
    msg = str(exc.value)
    assert "check_port_compatibility" in msg
    assert "allow_type_mismatch" not in msg
    assert len(c.insts) == 2


def test_matching_ports_route_with_check_enabled() -> None:
    c = gf.Component()
    s1 = c << gf.components.straight(cross_section="strip")
    s2 = c << gf.components.straight(cross_section="strip")
    s2.move((100, 50))
    routes = route_bundle(
        c,
        [s1.ports["o2"]],
        [s2.ports["o1"]],
        cross_section="strip",
        check_port_compatibility=True,
    )
    assert len(routes) == 1


def test_sorted_bundle_checks_resolved_pairs() -> None:
    # Compatible geometry pairing: bottom=0.5um, top=1.0um on both sides.
    xs_narrow = gf.cross_section.strip(width=0.5)
    xs_wide = gf.cross_section.strip(width=1.0)
    c_ok = gf.Component()
    w1 = c_ok << gf.components.straight(cross_section=xs_narrow)
    m1 = c_ok << gf.components.straight(cross_section=xs_wide)
    m1.movey(40)
    w2 = c_ok << gf.components.straight(cross_section=xs_narrow)
    m2 = c_ok << gf.components.straight(cross_section=xs_wide)
    w2.movex(100)
    m2.move((100, 40))
    routes = route_bundle(
        c_ok,
        [w1.ports["o2"], m1.ports["o2"]],
        [m2.ports["o1"], w2.ports["o1"]],
        sort_ports=True,
        check_port_compatibility=True,
    )
    assert len(routes) == 2

    # Swapped right-hand y positions cause sort_ports to pair 0.5um with 1.0um.
    c_bad = gf.Component()
    w1 = c_bad << gf.components.straight(cross_section=xs_narrow)
    m1 = c_bad << gf.components.straight(cross_section=xs_wide)
    m1.movey(40)
    m2 = c_bad << gf.components.straight(cross_section=xs_wide)
    w2 = c_bad << gf.components.straight(cross_section=xs_narrow)
    m2.movex(100)
    w2.move((100, 40))
    with pytest.raises(ValueError, match="Cannot route port"):
        route_bundle(
            c_bad,
            [w1.ports["o2"], m1.ports["o2"]],
            [w2.ports["o1"], m2.ports["o1"]],
            sort_ports=True,
            check_port_compatibility=True,
        )
    assert len(c_bad.insts) == 4


def test_check_port_pairs_length_mismatch() -> None:
    wg = gf.components.straight(cross_section="strip")
    with pytest.raises(ValueError, match="ports1=2 and ports2=1 must be equal"):
        check_port_pairs([wg.ports["o2"], wg.ports["o2"]], [wg.ports["o1"]])


def test_check_port_pairs_flags_and_sorted_mode() -> None:
    wg = gf.components.straight(cross_section="strip")
    metal = gf.components.straight(cross_section="metal_routing")

    check_port_pairs(
        [wg.ports["o2"]],
        [metal.ports["o1"]],
        allow_width_mismatch=True,
        allow_layer_mismatch=True,
        allow_type_mismatch=True,
    )

    ports1 = [wg.ports["o2"], metal.ports["o2"]]
    ports2 = [metal.ports["o1"], wg.ports["o1"]]
    check_port_pairs(ports1, ports2, sort_ports=True)
    with pytest.raises(ValueError, match="layer") as exc:
        check_port_pairs(ports1, ports2, sort_ports=False)
    assert "allow_layer_mismatch" not in str(exc.value)
    with pytest.raises(ValueError, match="layer") as exc:
        check_port_pairs(ports1, [metal.ports["o1"]] * 2, sort_ports=True)
    assert "allow_layer_mismatch" not in str(exc.value)


def test_check_port_pairs_unnamed_layer_and_anchors() -> None:
    xs1 = gf.cross_section.cross_section(width=1.0, layer=(997, 0), domain="optical")
    xs2 = gf.cross_section.cross_section(width=1.0, layer=(998, 0), domain="optical")
    s1 = gf.components.straight(cross_section=xs1)
    s2 = gf.components.straight(cross_section=xs2)
    with pytest.raises(ValueError, match=r"layer '997/0' != '998/0'"):
        check_port_pairs([(s1.ports["o2"], s2.ports["o1"])])

    # Geometric (x, y, angle) anchors have no port profile and are skipped.
    c = gf.Component()
    s = c << gf.components.straight(cross_section="strip")
    routes = route_bundle(
        c,
        [s.ports["o2"]],
        [(80.0, 0.0, 180.0)],
        cross_section="strip",
        check_port_compatibility=True,
    )
    assert len(routes) == 1


def test_route_bundle_sorted_mixed_port_and_coordinate_anchors() -> None:
    xs_narrow = gf.cross_section.strip(width=0.5)
    xs_wide = gf.cross_section.strip(width=1.0)

    # Swapping the order of a port and a coordinate anchor should still succeed
    # when sort_ports=True pairs matching ports together and the mismatched-width
    # port lands on the coordinate anchor.
    c_ok = gf.Component()
    w1 = c_ok << gf.components.straight(cross_section=xs_narrow)
    m1 = c_ok << gf.components.straight(cross_section=xs_wide)
    m1.movey(40)
    m2 = c_ok << gf.components.straight(cross_section=xs_wide)
    m2.move((100, 40))

    ports1 = [w1.ports["o2"], m1.ports["o2"]]
    ports2 = [m2.ports["o1"], (100.0, 0.0, 180.0)]
    check_port_pairs(ports1, ports2, sort_ports=True)
    routes = route_bundle(
        c_ok,
        ports1,
        ports2,
        sort_ports=True,
        check_port_compatibility=True,
    )
    assert len(routes) == 2

    # When geometry pairs the narrow port with the wide port and the wide port
    # with the coordinate anchor, the planned-pair check must still reject it.
    c_bad = gf.Component()
    w1 = c_bad << gf.components.straight(cross_section=xs_narrow)
    m1 = c_bad << gf.components.straight(cross_section=xs_wide)
    m1.movey(40)
    m2 = c_bad << gf.components.straight(cross_section=xs_wide)
    m2.move((100, 0))
    with pytest.raises(ValueError, match=r"width 0\.5 != 1\.0"):
        route_bundle(
            c_bad,
            [w1.ports["o2"], m1.ports["o2"]],
            [m2.ports["o1"], (100.0, 40.0, 180.0)],
            sort_ports=True,
            check_port_compatibility=True,
        )
    assert len(c_bad.insts) == 3


def test_route_bundle_electrical_compatibility_and_auto_taper() -> None:
    c_fail = gf.Component()
    m1 = c_fail << gf.components.straight(width=5.0, cross_section="metal_routing")
    m2 = c_fail << gf.components.straight(width=10.0, cross_section="metal_routing")
    m2.movex(50)
    with pytest.raises(ValueError, match=r"width 5\.0 != 10\.0") as exc:
        route_bundle_electrical(
            c_fail,
            [m1.ports["o2"]],
            [m2.ports["o1"]],
            cross_section="metal_routing",
            check_port_compatibility=True,
        )
    assert "check_port_compatibility" in str(exc.value)
    assert "allow_width_mismatch" not in str(exc.value)
    assert len(c_fail.insts) == 2

    c_taper = gf.Component()
    m1 = c_taper << gf.components.straight(width=5.0, cross_section="metal_routing")
    m2 = c_taper << gf.components.straight(width=10.0, cross_section="metal_routing")
    m2.movex(80)
    routes = route_bundle_electrical(
        c_taper,
        [m1.ports["o2"]],
        [m2.ports["o1"]],
        cross_section="metal_routing",
        auto_taper=True,
        taper="taper",
        check_port_compatibility=True,
    )
    assert len(routes) == 1


def test_route_bundle_electrical_auto_taper_failure_leaves_component_unchanged() -> (
    None
):
    xs_m1 = gf.cross_section.metal1(width=10.0)
    xs_m2_narrow = gf.cross_section.metal2(width=5.0)
    xs_m2_wide = gf.cross_section.metal2(width=10.0)

    c = gf.Component()
    s1 = c << gf.components.straight(cross_section=xs_m2_narrow)
    s2 = c << gf.components.straight(cross_section=xs_m2_wide)
    s2.movex(80)
    before_insts = list(c.insts)

    # s1 tapers onto xs_m1 (layer M1) while s2 stays on M2, so the final check
    # fails with a layer mismatch; no taper instance may remain in `c`.
    with pytest.raises(ValueError, match="layer"):
        route_bundle_electrical(
            c,
            [s1.ports["o2"]],
            [s2.ports["o1"]],
            cross_section=xs_m1,
            auto_taper=True,
            taper="taper",
            check_port_compatibility=True,
        )
    assert list(c.insts) == before_insts
    assert len(c.insts) == 2
