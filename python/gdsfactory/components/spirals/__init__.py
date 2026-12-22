"""Spirals component factories."""

from __future__ import annotations

from typing import TYPE_CHECKING

from gdsfactory._lazy import _lazy_getattr, _lazy_package

if TYPE_CHECKING:
    from gdsfactory._cell import _Cell

    def __getattr__(name: str) -> _Cell[...]: ...


_MODULES = ()

# fmt: off
_EXPORTS = {
    "_electrical_straight": "spiral_heater",
    "_spiral_archimedean": "spiral_double",
    "delay_snake": "delay_snake",
    "delay_snake2": "delay_snake2",
    "delay_snake_sbend": "delay_snake_sbend",
    "spiral": "spiral",
    "spiral_archimedes": "spiral_archimedes",
    "spiral_double": "spiral_double",
    "spiral_fermat": "spiral_fermat",
    "spiral_inductor": "spiral_inductor",
    "spiral_logarithmic": "spiral_logarithmic",
    "spiral_racetrack": "spiral_heater",
    "spiral_racetrack_fixed_length": "spiral_heater",
    "spiral_racetrack_heater_doped": "spiral_heater",
    "spiral_racetrack_heater_metal": "spiral_heater",
    "spiral_rectangular": "spiral_rectangular",
}
# fmt: on

if not TYPE_CHECKING:

    @_lazy_package
    def __getattr__(name: str) -> object:
        return _lazy_getattr(__name__, globals(), _EXPORTS, _MODULES, name)


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_EXPORTS) | set(_MODULES))


__all__ = [*_EXPORTS]
