from __future__ import annotations

import pytest

import gdsfactory as gf

try:
    from gdsfactory.component_functions.quantum.resonator import _cpw_cross_section
except Exception:  # gdsfactory10 does not carry it
    _cpw_cross_section = None


@pytest.mark.parametrize("layer", [(1, 0), (41, 0)])
@pytest.mark.parametrize("port_type", ["electrical", "optical"])
@pytest.mark.accepted_divergence(
    "resonator_lumped does not propagate `port_type` overrides to all "
    "ports (its output port stays 'unspecified') and its netlist has "
    "8 nets vs gdsfactory's 7 (see divergences.toml)"
)
def test_resonator_lumped_port_types(
    layer: gf.typings.LayerSpec, port_type: str
) -> None:
    """Explicit resonator port types override the layer's extrusion policy."""
    c = gf.c.resonator_lumped(layer_metal=layer, port_type=port_type)
    assert {p.name for p in c.ports} == {"input", "output"}
    assert all(p.port_type == port_type for p in c.ports)
    netlist = c.get_netlist(on_dangling_port="ignore")
    assert "output" in netlist["ports"]
    assert len(netlist["nets"]) == 7


@pytest.mark.skip(
    reason="decided: gdsfactory10 does not expose the private `_cpw_cross_section`"
)
def test_cpw_sections() -> None:
    """The CPW consists of a center conductor and two disjoint gap strips."""
    xs = _cpw_cross_section(width=10, gap=6, layer_metal=(1, 0), layer_gap=(2, 0))
    sections = xs.get_sections()
    assert sorted((s.layer.layer, s.section_min, s.section_max) for s in sections) == [
        (1, -5, 5),
        (2, -11, -5),
        (2, 5, 11),
    ]


@pytest.mark.parametrize("factory", [gf.c.straight, gf.c.bend_circular])
@pytest.mark.accepted_divergence(
    "gdsfactory10 records default parameter values (including `port_type`) in "
    "`Component.settings.model_dump()`, whereas gdsfactory omits unset defaults"
)
def test_port_override_preserves_default_cell(
    factory: gf.typings.ComponentFactory,
) -> None:
    """Electrical overrides neither mutate nor replace cached optical cells."""
    optical = factory()
    electrical = factory(port_type="electrical")
    assert all(p.port_type == "optical" for p in optical.ports)
    assert all(p.port_type == "electrical" for p in electrical.ports)
    assert "port_type" not in optical.settings.model_dump()
    assert electrical.settings["port_type"] == "electrical"
