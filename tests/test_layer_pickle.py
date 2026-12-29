"""Named layers keep their identity when copied or pickled."""

import copy
import pickle

from gdsfactory.technology import LayerMap


class _Layers(LayerMap):
    WG = (1, 0)
    METAL = (41, 2)


def test_a_layer_survives_pickling_and_copying() -> None:
    layer = _Layers.METAL
    for other in (
        pickle.loads(pickle.dumps(layer)),
        copy.copy(layer),
        copy.deepcopy(layer),
    ):
        assert other == layer
        assert tuple(other) == (41, 2)
        assert hash(other) == hash(layer)
        assert str(other) == str(layer)
