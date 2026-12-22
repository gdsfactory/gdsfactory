"""Mems component factories."""

from __future__ import annotations

from typing import TYPE_CHECKING

from gdsfactory._lazy import _lazy_getattr, _lazy_package

if TYPE_CHECKING:
    from .anchored_flexure import anchored_flexure as anchored_flexure
    from .bent_beam import bent_beam as bent_beam
    from .bolometer import bolometer as bolometer
    from .cantilever import cantilever as cantilever
    from .comb_drive import comb_drive as comb_drive
    from .doubly_clamped_beam import doubly_clamped_beam as doubly_clamped_beam
    from .folded_spring import folded_spring as folded_spring
    from .gear import gear as gear

    def __getattr__(name: str) -> object: ...


_MODULES = ()

# fmt: off
_EXPORTS = {
    "anchored_flexure": "anchored_flexure",
    "bent_beam": "bent_beam",
    "bolometer": "bolometer",
    "cantilever": "cantilever",
    "comb_drive": "comb_drive",
    "doubly_clamped_beam": "doubly_clamped_beam",
    "folded_spring": "folded_spring",
    "gear": "gear",
}
# fmt: on

if not TYPE_CHECKING:

    @_lazy_package
    def __getattr__(name: str) -> object:
        return _lazy_getattr(__name__, globals(), _EXPORTS, _MODULES, name)


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_EXPORTS) | set(_MODULES))


__all__ = [*_EXPORTS]
