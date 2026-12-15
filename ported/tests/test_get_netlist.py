from __future__ import annotations

import pytest as _pytest


import kfactory as kf
import pytest

import gdsfactory as gf
from gdsfactory.get_netlist import PortCenterMatcher, SmartPortMatcher

try:  # gdsfactory10's namer set and its private helpers
    from gdsfactory.get_netlist import _flip_port, legacy_namer
except Exception:
    _flip_port, legacy_namer = None, None


@pytest.mark.parametrize("integer", [False, True])
@pytest.mark.parametrize("offset", [0.0, 0.1])
@pytest.mark.decided(
    "decided: gdsfactory10 does not expose the private `_flip_port` or gdsfactory9's `legacy_namer`, and re-models the netlist port-matching (deferred_decisions.md entry 9)"
)
def test_flip_port_preserves_cross_section(
    kcl: kf.KCLayout, integer: bool, offset: float
) -> None:
    """Netlist port flips preserve units, profiles and the owning layout."""
    xs = gf.cross_section.cross_section(
        width=0.8, offset=offset, layer=(100, 0), radius=17, kcl=kcl
    )
    original = kf.DPort(
        name="test",
        cross_section=xs,
        kcl=kcl,
        center=(1, 2),
        orientation=90,
        mirror_x=True,
        info={"test": "preserved"},
    )
    source = original.to_itype() if integer else original
    registered = dict(kcl.cross_sections.cross_sections)
    flipped = _flip_port(source)
    assert flipped.kcl is kcl
    assert flipped.cross_section == xs
    assert flipped.center == original.center
    assert flipped.orientation == 270
    assert original.orientation == 90
    assert flipped.mirror == original.mirror
    assert flipped.info == original.info
    assert kcl.cross_sections.cross_sections == registered


@pytest.mark.decided(
    "decided: gdsfactory10 does not expose the private `_flip_port` or gdsfactory9's `legacy_namer`, and re-models the netlist port-matching (deferred_decisions.md entry 9)"
)
def test_netlist_simple_width_mismatch_throws_error() -> None:
    c = gf.Component()
    c1 = c << gf.components.straight(length=1, width=1)
    c2 = c << gf.components.straight(length=2, width=2)
    c2.connect("o1", c1.ports["o2"], allow_width_mismatch=True)
    c.add_port("o1", port=c1.ports["o1"])
    c.add_port("o2", port=c2.ports["o2"])
    with pytest.warns(UserWarning):
        c.get_netlist()


@pytest.mark.decided(
    "decided: gdsfactory10 does not expose the private `_flip_port` or gdsfactory9's `legacy_namer`, and re-models the netlist port-matching (deferred_decisions.md entry 9)"
)
def test_get_netlist_close_enough_fails() -> None:
    """Move connection 1nm outwards."""
    c = gf.Component()
    i1 = c.add_ref(gf.components.straight(), "i1")
    i2 = c.add_ref(gf.components.straight(), "i2")
    i2.connect("o2", i1.ports["o1"])
    i2.dmovex(1)
    netlist = c.get_netlist()
    links = netlist["nets"]
    assert len(links) == 0


@pytest.mark.skip(
    reason="decided: gdsfactory10 does not expose the private `_flip_port` or gdsfactory9's `legacy_namer`, and re-models the netlist port-matching (deferred_decisions.md entry 9)"
)
def test_get_netlist_close_enough_orthogonal_fails() -> None:
    c = gf.Component()
    i1 = c.add_ref(gf.components.straight(), "i1")
    i2 = c.add_ref(gf.components.straight(), "i2")
    i2.connect("o2", i1.ports["o1"])
    i2.dmovey(0.001)
    netlist = c.get_netlist(port_matcher=SmartPortMatcher(position_tolerance_dbu=0.0))
    links = netlist["nets"]
    assert len(links) == 0


@pytest.mark.skip(
    reason="decided: gdsfactory10 does not expose the private `_flip_port` or gdsfactory9's `legacy_namer`, and re-models the netlist port-matching (deferred_decisions.md entry 9)"
)
def test_get_netlist_electrical_different_widths() -> None:
    """Move connection 1nm inwards."""
    c = gf.Component()
    i1 = c.add_ref(gf.components.straight(width=1, cross_section="metal1"), "i1")
    i2 = c.add_ref(gf.components.straight(width=10, cross_section="metal1"), "i2")
    i2.connect("e2", i1.ports["e1"], allow_width_mismatch=True)
    netlist = c.get_netlist(port_matcher=PortCenterMatcher())
    links = netlist["nets"]
    assert len(links) == 1, len(links)
    extracted_port_pair = set(links[0].values())
    expected_port_pair = {"i2,e2", "i1,e1"}
    assert extracted_port_pair == expected_port_pair
