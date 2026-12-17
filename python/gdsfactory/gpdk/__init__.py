"""Generic technology declaration and process data."""

from __future__ import annotations

from typing import TYPE_CHECKING

from gdsfactory._removed import module_getattr, removed
from gdsfactory.gpdk._generic import LAYER_CONNECTIVITY as LAYER_CONNECTIVITY
from gdsfactory.gpdk._generic import (
    LAYER_VIEWS,
)
from gdsfactory.gpdk._generic import PORT_LAYER_TO_TYPE as PORT_LAYER_TO_TYPE
from gdsfactory.gpdk._generic import (
    PORT_MARKER_LAYER_TO_TYPE as PORT_MARKER_LAYER_TO_TYPE,
)
from gdsfactory.gpdk._generic import (
    PORT_TYPE_TO_MARKER_LAYER as PORT_TYPE_TO_MARKER_LAYER,
)
from gdsfactory.gpdk.layer_map import LAYER
from gdsfactory.gpdk.layer_stack import LAYER_STACK
from gdsfactory.typings import RoutingStrategy as RoutingStrategy

if TYPE_CHECKING:
    from gdsfactory.gpdk.tech import TECH
__all__ = ["LAYER", "LAYER_STACK", "LAYER_VIEWS", "TECH"]

removed("gdsfactory.gpdk", "get_generic_pdk", "use gf.gpdk.TECH")
removed(
    "gdsfactory.gpdk",
    "PATH",
    "gdsfactory10 has no global path set; the project and store own their paths ",
)


def __getattr__(name: str) -> object:
    if name == "TECH":
        from gdsfactory.gpdk.tech import TECH

        return TECH
    return module_getattr(__name__, name)
