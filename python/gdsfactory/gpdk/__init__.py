"""gdsfactory10's mirror of gdsfactory9's ``gpdk/__init__.py``.

The generic PDK is gdsfactory10's own, built from `gdsfactory.technology` (the layer map and
layer stack) and, for now, it *is* the demo project's PDK: its layers are the
demo's, and `gdsfactory.generic_tech` aliases onto it. Its `.activate()` is a warning
no-op: the project owns the PDK, there is no global activation.
"""

from __future__ import annotations

from gdsfactory._removed import module_getattr, removed
from gdsfactory.gpdk._generic import LAYER_CONNECTIVITY as LAYER_CONNECTIVITY
from gdsfactory.gpdk._generic import (
    LAYER_VIEWS,
    get_generic_pdk,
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

__all__ = ["LAYER", "LAYER_STACK", "LAYER_VIEWS", "get_generic_pdk"]

# gdsfactory exposes `gpdk.PDK` lazily through a module `__getattr__` (there is
# no `PDK` binding); gdsfactory10 does the same and returns the real `Pdk` from
# `get_generic_pdk`, which is `@cache`d, so it is built once and
# `isinstance(PDK, Pdk)` holds. `.activate()` on it only warns.

# gdsfactory9's gpdk reads ``PATH.klayout_yaml``; gdsfactory10 has no global path set.
removed(
    "gdsfactory.gpdk",
    "PATH",
    "gdsfactory10 has no global path set; the project and store own their paths ",
)


from gdsfactory.pdk import Pdk as _Pdk


def __getattr__(name: str) -> _Pdk:
    if name == "PDK":
        return get_generic_pdk()
    return module_getattr(__name__, name)
