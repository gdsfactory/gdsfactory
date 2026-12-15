from __future__ import annotations

import pytest

import gdsfactory as gf


@pytest.mark.parametrize("layer", [(1, 0), (41, 0)])
@pytest.mark.parametrize("port_type", ["electrical", "optical"])
def test_resonator_cpw_port_types(
    layer: gf.typings.LayerSpec, port_type: str
) -> None:
    """Explicit resonator port types override the layer's extrusion policy."""
    c = gf.c.resonator_cpw(layer_metal=layer, port_type=port_type)
    assert {p.name for p in c.ports} == {"input", "output"}
    assert all(p.port_type == port_type for p in c.ports)


def test_resonator_radius_is_geometry() -> None:
    """Changing meander radii must not re-register the same physical profile."""
    for radius in (20.0, 30.0):
        lumped = gf.c.resonator_lumped(inductor_radius=radius)
        assert lumped.info["inductor_radius"] == radius
        cpw = gf.c.resonator_cpw(meander_pitch=2 * radius)
        assert cpw.ports["input"].width == 10
