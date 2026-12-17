"""Process values are data. Only a build selects a store and a grid."""

import math
from pathlib import Path

import gdsfactory as gf
import pytest
from gdsfactory.technology import LayerMap


def test_native_policy_and_stack_have_stable_process_bytes() -> None:
    from gdsfactory._context import _process_entries, _restore_technology
    from gdsfactory.technology import LayerLevel, LayerStack

    layers = gf.gpdk.LAYER
    tech = gf.gpdk.TECH.copy(
        layer_transitions={layers.WG: "width", (layers.WG, layers.M3): "via"},
        layer_stack=LayerStack(
            layers={
                "core": LayerLevel(layer="WG", bias=(1, 2), z_to_bias=([0, 1], [0, -1]))
            }
        ),
    )
    entries = dict(_process_entries(tech))
    restored = _restore_technology(entries)
    assert restored.layer_transitions == tech.layer_transitions
    assert dict(_process_entries(restored)) == entries
    generic = dict(_process_entries(gf.gpdk.TECH))
    assert dict(_process_entries(_restore_technology(generic))) == generic


def test_technology_is_an_independent_value() -> None:
    constants = {"pitch": 2.0}
    layers = LayerMap("blue", WG=(31, 0))
    base = gf.Technology(layers=layers, constants=constants)
    constants["pitch"] = 100
    assert base.get_constant("pitch") == 2
    with pytest.raises(TypeError):
        from typing import cast

        cast(dict[str, float], base.constants)["pitch"] = 3
    with pytest.raises(AttributeError):
        base.__setattr__("dbu", 1)
    assert base.dbu == 0.001
    derived = base.copy(dbu=0.0005)
    assert derived.dbu == 0.0005
    assert base.dbu == 0.001
    assert derived.get_layer("WG") == (31, 0)
    for attr in (
        "cells",
        "cross_sections",
        "get_component",
        "activate",
        "get_cross_section",
    ):
        assert not hasattr(base, attr)
    for module, name in (
        (gf, "Pdk"),
        (gf, "get_active_pdk"),
        (gf.pdk, "Pdk"),
        (gf.pdk, "get_active_pdk"),
        (gf.gpdk, "get_generic_pdk"),
    ):
        assert name not in vars(module)
        with pytest.raises(gf.MigrationError, match="Technology|TECH|get_technology"):
            getattr(module, name)


@pytest.mark.parametrize("dbu", [0, -1, True, math.inf, math.nan])
def test_technology_invalid_units(dbu: float) -> None:
    with pytest.raises(ValueError, match="dbu"):
        gf.Technology(layers=LayerMap("blue", WG=(31, 0)), dbu=dbu)


def test_placed_component_keeps_the_parent_grid() -> None:
    blue = gf.gpdk.TECH.copy(dbu=0.0005)
    with gf.build(tech=blue):
        parent = gf.Component()
        instance = parent << gf.c.straight(length=2.0005)
    placed = instance.to_component()
    assert placed.tech is blue
    assert placed.kcl.dbu == 0.0005
    assert placed.dxmax == 2.0005
    assert placed.area("WG") == pytest.approx(1.00025)


def test_export_keeps_receiver_units(tmp_path: Path) -> None:
    blue = gf.gpdk.TECH.copy(dbu=0.0005)
    with gf.build(tech=blue):
        cell = gf.c.straight(length=2.0005)
    path = tmp_path / "blue.gds"
    cell.write(str(path))
    with gf.build(tech=blue):
        loaded = gf.Component.read(str(path))
        assert loaded.dxmax == pytest.approx(2.0005)
        assert loaded.tech is blue
    with pytest.raises(ValueError, match="grid"):
        gf.write_gds([cell, gf.Component()], str(path))


def test_build_technology_and_standalone_component() -> None:
    blue = gf.Technology(layers=LayerMap("blue", WG=(31, 0)), dbu=0.0005)
    red = gf.Technology(layers=LayerMap("red", WG=(41, 0)))
    c = gf.Component(tech=blue)
    with gf.build(tech=red):
        assert gf.get_layer("WG") == (41, 0)
        c.add_polygon([(0, 0), (1.0005, 0), (1.0005, 2), (0, 2)], layer="WG")
        assert c.layers == [(31, 0)]
        assert c.dxmax == 1.0005
        assert c.extract(["WG"]).layers == [(31, 0)]
        assert c.get_polygons(layers=["WG"])
        edited = c.copy()
        edited.remap_layers({"WG": (45, 0)})
        assert edited.layers == [(45, 0)]
        for merged in (
            gf.boolean(c, c, "or", layer="WG"),
            gf.select(c, c, layer1="WG"),
        ):
            assert merged.tech is blue
            assert merged.dxmax == 1.0005
            assert merged.layers == [(31, 0)]
        with pytest.raises(ValueError, match="grid"):
            gf.boolean(c, gf.Component(), "or")
        with pytest.raises(ValueError, match="grid"):
            gf.select(c, gf.Component())
        assert gf.get_layer("WG") == (41, 0)
        with pytest.raises(ValueError, match="grid|technology"):
            gf.Component().add_ref(c)
    with gf.build(tech=blue):
        assert gf.get_layer("WG") == (31, 0)
        assert gf.kcl.dbu == 0.0005
    assert c.dxmax == 1.0005
