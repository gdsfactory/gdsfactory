"""Analog component factories."""

from __future__ import annotations

from typing import TYPE_CHECKING

from gdsfactory._lazy import _lazy_getattr, _lazy_package

if TYPE_CHECKING:
    from gdsfactory._cell import _Cell

    def __getattr__(name: str) -> _Cell[...]: ...


_MODULES = ()

# fmt: off
_EXPORTS = {
    "inductor": "inductors",
    "interdigital_capacitor": "interdigital_capacitor",
    "interdigitated_electrodes": "interdigitated_electrodes",
    "stacked_transformer": "transformers",
    "symmetric_transformer": "transformers",
    "transformer_concentric_secondary": "transformers",
    "via3": "transformers",
}
# fmt: on

if not TYPE_CHECKING:

    @_lazy_package
    def __getattr__(name: str) -> object:
        return _lazy_getattr(__name__, globals(), _EXPORTS, _MODULES, name)


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_EXPORTS) | set(_MODULES))


__all__ = [*_EXPORTS]
