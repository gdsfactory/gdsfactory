"""Generic fallback for builds with no technology dependency."""

from gdsfactory.gpdk._generic import LAYER_CONNECTIVITY, LAYER_VIEWS
from gdsfactory.gpdk._layers import LAYERS
from gdsfactory.gpdk.layer_map import LAYER
from gdsfactory.gpdk.layer_stack import LAYER_STACK
from gdsfactory.gpdk.simulation_settings import materials_index
from gdsfactory.pdk import GenericConstants, Technology
from gdsfactory.technology.layer_map import LayerMap

__all__ = ["TECH"]

TECH = Technology(
    name="generic",
    layers=LayerMap("generic", **{**LAYERS, **dict(LAYER.items())}),
    layer_stack=LAYER_STACK,
    layer_views=LAYER_VIEWS,
    layer_transitions={
        tuple(LAYER.WG): "taper",
        tuple(LAYER.M3): "taper_electrical",
    },
    constants=GenericConstants(),
    materials=materials_index,
    connectivity=LAYER_CONNECTIVITY,
)
