"""gdsfactory10's mirror of gdsfactory9's ``generic_tech/__init__.py``.

gdsfactory9's ``generic_tech`` is a deprecated alias of ``gpdk``; the gdsfactory10
mirror re-exports the same names from :mod:`gdsfactory.gpdk`.
"""

from __future__ import annotations

from gdsfactory.gpdk import (
    LAYER,
    LAYER_CONNECTIVITY,
    LAYER_STACK,
    PDK,
    PORT_LAYER_TO_TYPE,
    PORT_MARKER_LAYER_TO_TYPE,
    PORT_TYPE_TO_MARKER_LAYER,
    get_generic_pdk,
)

__all__ = [
    "LAYER",
    "LAYER_CONNECTIVITY",
    "LAYER_STACK",
    "PDK",
    "PORT_LAYER_TO_TYPE",
    "PORT_MARKER_LAYER_TO_TYPE",
    "PORT_TYPE_TO_MARKER_LAYER",
    "get_generic_pdk",
]
