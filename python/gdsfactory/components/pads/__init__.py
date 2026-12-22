"""Pads component factories."""

from __future__ import annotations

from typing import TYPE_CHECKING

from gdsfactory._lazy import _lazy_getattr, _lazy_package

if TYPE_CHECKING:
    from gdsfactory._cell import _Cell

    def __getattr__(name: str) -> _Cell[...]: ...


_MODULES = ()

# fmt: off
_EXPORTS = {
    "bump_pad": "bump_pad",
    "bump_pad_grid": "bump_pad",
    "pad": "pad",
    "pad_array": "pad",
    "pad_array0": "pad",
    "pad_array180": "pad",
    "pad_array270": "pad",
    "pad_array90": "pad",
    "pad_gs": "pad_gsg",
    "pad_gsg": "pad_gsg",
    "pad_gsg_open": "pad_gsg",
    "pad_gsg_short": "pad_gsg",
    "pad_rectangular": "pad",
    "pad_small": "pad",
    "pads_shorted": "pads_shorted",
    "rectangle_with_slits": "rectangle_with_slits",
}
# fmt: on

if not TYPE_CHECKING:

    @_lazy_package
    def __getattr__(name: str) -> object:
        return _lazy_getattr(__name__, globals(), _EXPORTS, _MODULES, name)


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_EXPORTS) | set(_MODULES))


__all__ = [*_EXPORTS]
