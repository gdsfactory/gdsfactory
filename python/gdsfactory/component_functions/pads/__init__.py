"""Pads component factories."""

from __future__ import annotations

from typing import TYPE_CHECKING

from gdsfactory._lazy import _lazy_getattr, _lazy_package

if TYPE_CHECKING:
    from .bump_pad import bump_pad as bump_pad
    from .bump_pad import bump_pad_grid as bump_pad_grid
    from .pad import pad as pad
    from .pad import pad_array as pad_array
    from .pad import pad_array0 as pad_array0
    from .pad import pad_array90 as pad_array90
    from .pad import pad_array180 as pad_array180
    from .pad import pad_array270 as pad_array270
    from .pad import pad_rectangular as pad_rectangular
    from .pad import pad_small as pad_small
    from .pad_gsg import pad_gs as pad_gs
    from .pad_gsg import pad_gsg as pad_gsg
    from .pad_gsg import pad_gsg_open as pad_gsg_open
    from .pad_gsg import pad_gsg_short as pad_gsg_short
    from .pads_shorted import pads_shorted as pads_shorted
    from .rectangle_with_slits import rectangle_with_slits as rectangle_with_slits

    def __getattr__(name: str) -> object: ...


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
