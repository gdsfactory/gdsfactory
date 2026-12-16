from gdsfactory.gpdk import LAYER, LAYER_STACK
from gdsfactory.technology import LayerLevel, LayerStack, LogicalLayer


def test_layerstack_filtered() -> None:
    ls2 = LAYER_STACK.filtered(["metal1", "metal2"])
    assert len(ls2.layers) == 2, len(ls2.layers)


def test_layerstack_copy() -> None:
    ls1 = LAYER_STACK
    ls2 = LAYER_STACK.model_copy()
    ls2.layers["metal5"] = ls2.layers["metal1"]
    assert len(ls2.layers) == len(ls1.layers) + 1


def test_get_layer_to_mesh_order() -> None:
    ls = LayerStack(
        layers=dict(
            core=LayerLevel(
                layer=LogicalLayer(layer=LAYER.WG),
                thickness=0.22,
                zmin=0,
                mesh_order=1,
            ),
            slab=LayerLevel(
                layer=LogicalLayer(layer=LAYER.SLAB90),
                thickness=0.09,
                zmin=0,
                info={"mesh_order": 2},
            ),
            metal=LayerLevel(
                layer=LogicalLayer(layer=LAYER.HEATER),
                thickness=1.0,
                zmin=1.0,
            ),
        )
    )

    result = ls.get_layer_to_mesh_order()
    assert result[LogicalLayer(layer=LAYER.WG)] == 1
    assert result[LogicalLayer(layer=LAYER.SLAB90)] == 2
    assert result[LogicalLayer(layer=LAYER.HEATER)] == 3
