from pathlib import Path

from gdsfactory.technology import LayerViews

LAYERS_LYP = Path(__file__).resolve().parents[1] / "data" / "layers.lyp"


def test_yaml(tmp_path: Path) -> None:
    # Load from self-contained layer properties fixture
    lyp = LayerViews.from_lyp(str(LAYERS_LYP))
    assert {name: view.layer for name, view in lyp.layer_views.items()} == {
        "WG": (1, 0),
        "SLAB90": (2, 0),
        "M1": (41, 0),
        "MTOP": (49, 0),
        "TEXT": (66, 0),
    }

    # Export layer properties to a yaml file
    layer_yaml = str(tmp_path / "layers.yml")
    lyp.to_yaml(layer_yaml)

    # Load layer properties from yaml file and check that they're the same
    lyp_loaded = LayerViews.from_yaml(layer_yaml)
    assert lyp_loaded == lyp
