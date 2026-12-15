"""The demo project's layer map, over the SDK's helpers.

A project defines its own names: `LAYER = LayerMap('demo', …)` is in `demo.tech`
(generated from the map the demo drew with, by `scripts/gen_demo_tech.py`), and a
rename in a host's map editor writes back there. The names the cells use are
resolved in the build's context, which for a demo cell is the
demo's own map - so `demo.layers.WG` and `layer="WG"` mean what `demo.tech` says.

The SDK's `get_layer`/`layer_name` are re-exported for the cells that import them
from here; they resolve a name in the context's map, not in a frozen one.



"""

from gdsfactory.component_functions.layers import (
    LAYERS,
    get_layer,
    layer_name,
)
from demo.tech import LAYER  # noqa: F401

# The demo's own names, shadowing the SDK's map the star import brought in.
LAYERS = LAYER
