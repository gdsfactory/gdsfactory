"""Bends component factories."""

from __future__ import annotations

from typing import TYPE_CHECKING

from gdsfactory._lazy import _lazy_getattr, _lazy_package

if TYPE_CHECKING:
    from gdsfactory._cell import _Cell

    def __getattr__(name: str) -> _Cell[...]: ...


_MODULES = ()

# fmt: off
_EXPORTS = {
    "bend_circular": "bend_circular",
    "bend_circular180": "bend_circular",
    "bend_circular_all_angle": "bend_circular",
    "bend_circular_heater": "bend_circular_heater",
    "bend_euler": "bend_euler",
    "bend_euler180": "bend_euler",
    "bend_euler_all_angle": "bend_euler",
    "bend_euler_s": "bend_euler",
    "bend_modified_hermite": "bend_modified_hermite",
    "bend_modified_hermite180": "bend_modified_hermite",
    "bend_modified_hermite_all_angle": "bend_modified_hermite",
    "bend_modified_hermite_s": "bend_modified_hermite",
    "bend_s": "bend_s",
    "bend_s_mode_converter": "bend_s",
    "bend_s_offset": "bend_s",
    "bend_topic": "bend_topic",
    "bend_topic180": "bend_topic",
    "bend_topic_all_angle": "bend_topic",
    "bend_topic_s": "bend_topic",
    "bezier": "bend_s",
}
# fmt: on

if not TYPE_CHECKING:

    @_lazy_package
    def __getattr__(name: str) -> object:
        return _lazy_getattr(__name__, globals(), _EXPORTS, _MODULES, name)


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_EXPORTS) | set(_MODULES))


__all__ = [*_EXPORTS]
