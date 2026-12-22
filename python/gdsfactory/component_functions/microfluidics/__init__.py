"""Microfluidics component factories."""

from __future__ import annotations

from typing import TYPE_CHECKING

from gdsfactory._lazy import _lazy_getattr, _lazy_package

if TYPE_CHECKING:
    from .arrow_junction import arrow_junction as arrow_junction
    from .h_junction import h_junction as h_junction
    from .meander_channel import meander_channel as meander_channel
    from .t_junction import t_junction as t_junction

    def __getattr__(name: str) -> object: ...


_MODULES = ()

# fmt: off
_EXPORTS = {
    "arrow_junction": "arrow_junction",
    "h_junction": "h_junction",
    "meander_channel": "meander_channel",
    "t_junction": "t_junction",
}
# fmt: on

if not TYPE_CHECKING:

    @_lazy_package
    def __getattr__(name: str) -> object:
        return _lazy_getattr(__name__, globals(), _EXPORTS, _MODULES, name)


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_EXPORTS) | set(_MODULES))


__all__ = [*_EXPORTS]
