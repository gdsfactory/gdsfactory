"""Bends component factories."""

from __future__ import annotations

from typing import TYPE_CHECKING

from gdsfactory._lazy import _lazy_getattr, _lazy_package

if TYPE_CHECKING:
    from .bend_circular import bend_circular as bend_circular
    from .bend_circular import bend_circular180 as bend_circular180
    from .bend_circular import bend_circular_all_angle as bend_circular_all_angle
    from .bend_circular_heater import bend_circular_heater as bend_circular_heater
    from .bend_euler import bend_euler as bend_euler
    from .bend_euler import bend_euler180 as bend_euler180
    from .bend_euler import bend_euler_all_angle as bend_euler_all_angle
    from .bend_euler import bend_euler_s as bend_euler_s
    from .bend_modified_hermite import bend_modified_hermite as bend_modified_hermite
    from .bend_modified_hermite import (
        bend_modified_hermite180 as bend_modified_hermite180,
    )
    from .bend_modified_hermite import (
        bend_modified_hermite_all_angle as bend_modified_hermite_all_angle,
    )
    from .bend_modified_hermite import (
        bend_modified_hermite_s as bend_modified_hermite_s,
    )
    from .bend_s import bend_s as bend_s
    from .bend_s import bend_s_mode_converter as bend_s_mode_converter
    from .bend_s import bend_s_offset as bend_s_offset
    from .bend_s import bezier as bezier
    from .bend_topic import bend_topic as bend_topic
    from .bend_topic import bend_topic180 as bend_topic180
    from .bend_topic import bend_topic_all_angle as bend_topic_all_angle
    from .bend_topic import bend_topic_s as bend_topic_s

    def __getattr__(name: str) -> object: ...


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
