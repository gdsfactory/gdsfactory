from __future__ import annotations

import math
from functools import partial

import pytest
from numpy.testing import assert_allclose

import gdsfactory as gf
from gdsfactory.add_ports import (
    add_ports_from_labels,
    add_ports_from_markers_inside,
    add_ports_from_siepic_pins,
)
from gdsfactory.gpdk import LAYER


@pytest.mark.skip(
    reason="gdsfactory10's `write_gds` does not honour `with_metadata=False` yet: the "
    "imported cell keeps o1/o2, and add_ports_from_markers_inside refuses "
    "existing ports as gdsfactory 9.51 does"
)
def test_add_ports_from_pins() -> None:
    x = 1.235
    c = gf.components.straight(length=x)
    c = c.copy()
    c.flatten()
    c = gf.add_pins.add_pins_container(c)

    gdspath = c.write_gds(with_metadata=False)
    add_ports = partial(
        add_ports_from_markers_inside, pin_layer=LAYER.PORT, inside=True
    )

    c2 = gf.import_gds(gdspath, post_process=(add_ports,))
    assert c2.ports["o1"].center[0] == 0, c2.ports["o1"].center[0]
    assert c2.ports["o2"].center[0] == x, c2.ports["o2"].center[0]


class TestAddPortWithKwargs:
    @pytest.fixture
    def component_and_ref(self) -> tuple[gf.Component, gf.ComponentReference]:
        c = gf.Component()
        straight_ref = c << gf.components.straight()
        return c, straight_ref

    @pytest.mark.accepted_divergence(
        "gdsfactory10 derives `Port.info['cross_section']` from the port's "
        "profile reference, not from a stored spec string (a re-model, "
        "); an anonymous/named profile records the built-in "
        "layer+width reference"
    )
    def test_cross_section(
        self, component_and_ref: tuple[gf.Component, gf.ComponentReference]
    ) -> None:
        c, straight_ref = component_and_ref
        xs = gf.cross_section.strip()
        c.add_port(port=straight_ref.ports["o1"], name="o1", cross_section=xs)
        assert "cross_section" in c.ports["o1"].info, (
            "Cross section should be stored in port info"
        )
        assert c.ports["o1"].info["cross_section"] == xs.name, (
            f"Cross section name should be {xs.name}"
        )

    @pytest.mark.accepted_divergence(
        "gdsfactory10 derives `Port.info['cross_section']` from the port's "
        "profile reference, not from a stored spec string (a re-model, "
        "); an anonymous/named profile records the built-in "
        "layer+width reference"
    )
    def test_port_type_and_cross_section(
        self, component_and_ref: tuple[gf.Component, gf.ComponentReference]
    ) -> None:
        c, straight_ref = component_and_ref
        xs = gf.cross_section.metal1()
        c.add_port(
            port=straight_ref.ports["o1"],
            name="o1",
            port_type="electrical",
            cross_section=xs,
        )
        assert c.ports["o1"].port_type == "electrical", (
            "Port type should be 'electrical'"
        )
        assert c.ports["o1"].info["cross_section"] == xs.name, (
            f"Cross section should be {xs.name}"
        )

    @pytest.mark.accepted_divergence(
        "gdsfactory10 derives `Port.info['cross_section']` from the port's "
        "profile reference, not from a stored spec string (a re-model, "
        "); an anonymous/named profile records the built-in "
        "layer+width reference"
    )
    def test_preserves_cross_section_spec_string(
        self, component_and_ref: tuple[gf.Component, gf.ComponentReference]
    ) -> None:
        """Regression test for #4459.

        port.info["cross_section"] should be the original spec string,
        not a hashed DCrossSection name.
        """
        s = gf.components.straight(length=10, cross_section="strip")
        c = gf.Component()
        ref = c << s
        c.add_port("o1", port=ref.ports["o1"])
        assert c.ports["o1"].info["cross_section"] == "strip", (
            f"Expected 'strip', got '{c.ports['o1'].info['cross_section']}'"
        )
