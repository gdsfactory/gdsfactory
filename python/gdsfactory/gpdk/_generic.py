"""gdsfactory10's generic PDK: the demo project's layers, views and settings.

Kept out of `gpdk/__init__.py`, which only re-exports.

"""

from __future__ import annotations

from typing import TYPE_CHECKING

from gdsfactory.gpdk.layer_map import LAYER
from gdsfactory.technology.layer_views import LayerViews

if TYPE_CHECKING:
    pass


__all__ = [
    "LAYER_CONNECTIVITY",
    "LAYER_VIEWS",
    "PORT_LAYER_TO_TYPE",
    "PORT_MARKER_LAYER_TO_TYPE",
    "PORT_TYPE_TO_MARKER_LAYER",
]

# The layers that are drawn only as references: the wafer is never visible.
LAYER_VIEWS = LayerViews()
LAYER_VIEWS.add_layer_view("WAFER", tuple(LAYER.WAFER), visible=False)

PORT_MARKER_LAYER_TO_TYPE = {
    LAYER.PORT: "optical",
    LAYER.PORTE: "dc",
    LAYER.TE: "vertical_te",
    LAYER.TM: "vertical_tm",
}
"""gdsfactory's marker layer to port type, as gdsfactory's."""

PORT_LAYER_TO_TYPE = {
    LAYER.WG: "optical",
    LAYER.WGN: "optical",
    LAYER.SLAB150: "optical",
    LAYER.M1: "dc",
    LAYER.M2: "dc",
    LAYER.M3: "dc",
    LAYER.TE: "vertical_te",
    LAYER.TM: "vertical_tm",
}
"""gdsfactory's layer to port type, as gdsfactory's."""

PORT_TYPE_TO_MARKER_LAYER = {
    value: key for key, value in PORT_MARKER_LAYER_TO_TYPE.items()
}
"""gdsfactory's port type to marker layer, as gdsfactory's."""

LAYER_CONNECTIVITY = [
    ("NPP", "VIAC", "M1"),
    ("PPP", "VIAC", "M1"),
    ("M1", "VIA1", "M2"),
    ("M2", "VIA2", "M3"),
]
"""gdsfactory's via connectivity, as gdsfactory's."""
