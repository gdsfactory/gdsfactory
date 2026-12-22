"""Mmis component factories."""

from __future__ import annotations

from typing import TYPE_CHECKING

from gdsfactory._lazy import _lazy_getattr, _lazy_package

if TYPE_CHECKING:
    from gdsfactory._cell import _Cell

    def __getattr__(name: str) -> _Cell[...]: ...


_MODULES = ()

# fmt: off
_EXPORTS = {
    "mmi": "mmi",
    "mmi1x2": "mmi1x2",
    "mmi1x2_with_sbend": "mmi1x2_with_sbend",
    "mmi2x2": "mmi2x2",
    "mmi2x2_with_sbend": "mmi2x2_with_sbend",
    "mmi_90degree_hybrid": "mmi_90degree_hybrid",
    "mmi_tapered": "mmi_tapered",
}
# fmt: on

if not TYPE_CHECKING:

    @_lazy_package
    def __getattr__(name: str) -> object:
        return _lazy_getattr(__name__, globals(), _EXPORTS, _MODULES, name)


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_EXPORTS) | set(_MODULES))


__all__ = [*_EXPORTS]
