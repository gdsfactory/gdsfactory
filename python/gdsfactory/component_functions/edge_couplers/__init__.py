"""Edge couplers component factories."""

from __future__ import annotations

from typing import TYPE_CHECKING

from gdsfactory._lazy import _lazy_getattr, _lazy_package

if TYPE_CHECKING:
    from .edge_coupler_array import edge_coupler_array as edge_coupler_array
    from .edge_coupler_array import (
        edge_coupler_array_with_loopback as edge_coupler_array_with_loopback,
    )
    from .edge_coupler_array import edge_coupler_silicon as edge_coupler_silicon

    def __getattr__(name: str) -> object: ...


_MODULES = ()

# fmt: off
_EXPORTS = {
    "edge_coupler_array": "edge_coupler_array",
    "edge_coupler_array_with_loopback": "edge_coupler_array",
    "edge_coupler_silicon": "edge_coupler_array",
}
# fmt: on

if not TYPE_CHECKING:

    @_lazy_package
    def __getattr__(name: str) -> object:
        return _lazy_getattr(__name__, globals(), _EXPORTS, _MODULES, name)


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_EXPORTS) | set(_MODULES))


__all__ = [*_EXPORTS]
