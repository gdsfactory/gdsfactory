"""Spirals component factories."""

from __future__ import annotations

from typing import TYPE_CHECKING

from gdsfactory._lazy import _lazy_getattr, _lazy_package

if TYPE_CHECKING:
    from .delay_snake import delay_snake as delay_snake
    from .delay_snake2 import delay_snake2 as delay_snake2
    from .delay_snake_sbend import delay_snake_sbend as delay_snake_sbend
    from .spiral import spiral as spiral
    from .spiral_archimedes import spiral_archimedes as spiral_archimedes
    from .spiral_double import _spiral_archimedean as _spiral_archimedean
    from .spiral_double import spiral_double as spiral_double
    from .spiral_fermat import spiral_fermat as spiral_fermat
    from .spiral_heater import _electrical_straight as _electrical_straight
    from .spiral_heater import spiral_racetrack as spiral_racetrack
    from .spiral_heater import (
        spiral_racetrack_fixed_length as spiral_racetrack_fixed_length,
    )
    from .spiral_heater import (
        spiral_racetrack_heater_doped as spiral_racetrack_heater_doped,
    )
    from .spiral_heater import (
        spiral_racetrack_heater_metal as spiral_racetrack_heater_metal,
    )
    from .spiral_inductor import spiral_inductor as spiral_inductor
    from .spiral_logarithmic import spiral_logarithmic as spiral_logarithmic
    from .spiral_rectangular import spiral_rectangular as spiral_rectangular

    def __getattr__(name: str) -> object: ...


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
