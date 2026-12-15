from gdsfactory.technology import LayerView


def test_layer_view_str() -> None:
    lv = LayerView(color="#00FF00")
    assert str(lv)
