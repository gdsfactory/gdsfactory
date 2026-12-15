"""gdsfactory10's generic PDK: the demo project's layers, views and settings.

Kept out of `gpdk/__init__.py`, which only re-exports.

"""

from __future__ import annotations

from functools import cache
from typing import TYPE_CHECKING

from gdsfactory.gpdk.layer_map import LAYER
from gdsfactory.gpdk.layer_stack import LAYER_STACK
from gdsfactory.technology.layer_views import LayerViews

if TYPE_CHECKING:
    import gdsfactory as gf


__all__ = [
    "LAYER_CONNECTIVITY",
    "LAYER_VIEWS",
    "PORT_LAYER_TO_TYPE",
    "PORT_MARKER_LAYER_TO_TYPE",
    "PORT_TYPE_TO_MARKER_LAYER",
    "get_generic_pdk",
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


@cache
def get_generic_pdk() -> gf.Pdk:
    """The generic PDK: the demo project's layers and settings, built once."""
    from gdsfactory.cross_section.utils import _library_cross_sections
    from gdsfactory.gpdk.simulation_settings import materials_index
    from gdsfactory.pdk import GenericConstants, Pdk

    return Pdk(
        name="generic",
        layers=LAYER,
        layer_stack=LAYER_STACK,
        layer_views=LAYER_VIEWS,
        cross_sections=_library_cross_sections(),
        # gdsfactory's generic PDK tapers between layers with `taper` (optical)
        # and `taper_electrical` (metal), shared with `add_auto_tapers`.
        layer_transitions={
            tuple(LAYER.WG): "taper",
            tuple(LAYER.M3): "taper_electrical",
        },
        constants=GenericConstants(),
        materials_index=materials_index,
        connectivity=LAYER_CONNECTIVITY,
    )
