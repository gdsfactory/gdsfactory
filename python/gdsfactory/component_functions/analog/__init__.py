"""Analog component factories."""

from __future__ import annotations

from typing import TYPE_CHECKING

from gdsfactory._lazy import _lazy_getattr, _lazy_package

if TYPE_CHECKING:
    from .inductors import inductor as inductor
    from .interdigital_capacitor import interdigital_capacitor as interdigital_capacitor
    from .interdigitated_electrodes import (
        interdigitated_electrodes as interdigitated_electrodes,
    )
    from .transformers import stacked_transformer as stacked_transformer
    from .transformers import symmetric_transformer as symmetric_transformer
    from .transformers import (
        transformer_concentric_secondary as transformer_concentric_secondary,
    )
    from .transformers import via3 as via3

    def __getattr__(name: str) -> object: ...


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
