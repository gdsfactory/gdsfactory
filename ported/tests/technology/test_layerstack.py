import pytest
from pydantic import ValidationError

import gdsfactory as gf
from gdsfactory.gpdk import LAYER, LAYER_STACK
from gdsfactory.technology import LayerLevel, LayerStack, NormalVariation
from gdsfactory.technology.layer_stack import LogicalLayer

nm = 1e-3

skip_klayout = pytest.mark.decided(
    reason="this exercises klayout's `kdb` types/the 3D script; gdsfactory10 does not "
    "depend on klayout"
)
skip_pydantic = pytest.mark.accepted_divergence(
    "gdsfactory10 re-models the layer stack as dataclasses, not pydantic "
    "models, so `model_validate`/pydantic validation does not apply "
    ""
)


@skip_klayout
def test_layerstack_to_klayout_3d_script() -> None:
    script = LAYER_STACK.get_klayout_3d_script()

    assert "WG = input(1, 0)" in script
    assert "core = ((WG - DEEP_ETCH) - SHALLOW_ETCH)" in script
    assert "z(core, zstart: 0.0, zstop: 0.22" in script


@skip_klayout
def test_logical_and_derived_layer_sizing() -> None:
    component = gf.Component()
    component.add_polygon([(0, 0), (10, 0), (10, 10), (0, 10)], layer=(1, 0))
    component.add_polygon([(5, 0), (15, 0), (15, 10), (5, 10)], layer=(2, 0))
    layer1 = LogicalLayer(layer=(1, 0))
    layer2 = LogicalLayer(layer=(2, 0))

    sized_logical = layer1.sized(1000)
    sized_derived = (layer1 | layer2).sized(1000)

    assert layer1.get_shapes(component).bbox() == gf.kdb.Box(0, 0, 10_000, 10_000)
    assert sized_logical.get_shapes(component).bbox() == gf.kdb.Box(
        -1000, -1000, 11_000, 11_000
    )
    assert sized_derived.get_shapes(component).bbox() == gf.kdb.Box(
        -1000, -1000, 16_000, 11_000
    )


@pytest.mark.accepted_divergence(
    "gdsfactory10's `LogicalLayer(layer=LAYER.N)` preserves the layer name "
    "('N') rather than flattening a named `LayerValue` to its `(20, 0)` pair, "
    "so `LayerStack` round-trips by name through JSON and source interchange "
    "(tested in `tests/test_tech_interchange.py::test_a_named_layer_keeps_its_name`); "
    "`LayerValue` compares equal to `(20, 0)`, not `'N'`"
)
def test_doping_levels_are_on_the_stack() -> None:
    """pn layers 20-25 are present, and the core still wins an overlap."""
    expected = {
        "n": LAYER.N,
        "p": LAYER.P,
        "np": LAYER.NP,
        "pp": LAYER.PP,
        "npp": LAYER.NPP,
        "ppp": LAYER.PPP,
    }
    core = LAYER_STACK.layers["core"]
    for name, layer in expected.items():
        level = LAYER_STACK.layers[name]
        assert level.layer.layer == layer
        assert level.material == "si"
        assert level.thickness == core.thickness
        assert level.zmin == 0.0
        assert level.mesh_order > core.mesh_order


@skip_pydantic
def test_layer_level() -> None:
    layers = ["WG", (1, 0), LAYER.WG]
    thickness_variation = NormalVariation(
        sigma_basis="three_sigma_norm",
        scope="process",
        random_var="wg_thickness",
        sigma=5 * nm,
        percent=False,
        truncate_sigma=3,
    )
    sidewall_angle_variation = NormalVariation(
        sigma_basis="three_sigma_norm",
        scope="process",
        random_var="wg_sidewall_angle",
        sigma=2,
        percent=False,
        truncate_sigma=3,
    )

    for layer in layers:
        level = LayerLevel(
            layer=layer,
            thickness=220 * nm,
            thickness_variation=thickness_variation,
            material="Si",
            mesh_order=2,
            zmin=0,
            sidewall_angle=10,
            sidewall_angle_variation=sidewall_angle_variation,
        )
        assert level.thickness_variation == thickness_variation
        assert level.sidewall_angle_variation == sidewall_angle_variation
        level_layer = level.layer
        assert isinstance(level_layer, LogicalLayer)
        layer_ = gf.get_layer(level_layer.layer)
        assert isinstance(layer_, int)
        assert int(layer_) == 1, int(layer_)


@skip_pydantic
def test_layer_level_deprecated_tolerances() -> None:
    with pytest.warns(
        DeprecationWarning, match="will be removed in 10.0.0"
    ) as captured_warnings:
        level = LayerLevel(
            layer=LAYER.WG,
            thickness=220 * nm,
            thickness_tolerance=5 * nm,
            width_tolerance=5 * nm,
            zmin=0,
            zmin_tolerance=5 * nm,
            sidewall_angle_tolerance=2,
        )

    warning_messages = [str(warning.message) for warning in captured_warnings]
    for field_name in (
        "thickness_tolerance",
        "width_tolerance",
        "zmin_tolerance",
        "sidewall_angle_tolerance",
    ):
        assert any(
            f"LayerLevel.{field_name} is deprecated." in message
            for message in warning_messages
        )

    level_data = level.model_dump()
    assert level_data["thickness_tolerance"] == 5 * nm
    assert level_data["width_tolerance"] == 5 * nm
    assert level_data["zmin_tolerance"] == 5 * nm
    assert level_data["sidewall_angle_tolerance"] == 2

    properties = LayerLevel.model_json_schema()["properties"]
    assert properties["thickness_tolerance"]["deprecated"] is True
    assert properties["width_tolerance"]["deprecated"] is True
    assert properties["zmin_tolerance"]["deprecated"] is True
    assert properties["sidewall_angle_tolerance"]["deprecated"] is True


@skip_pydantic
def test_layer_level_rejects_non_mapping_input() -> None:
    with pytest.raises(ValidationError):
        LayerLevel.model_validate(None)
