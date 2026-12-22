"""Grating couplers component factories."""

from __future__ import annotations

from typing import TYPE_CHECKING

from gdsfactory._lazy import _lazy_getattr, _lazy_package

if TYPE_CHECKING:
    from .grating_coupler_array import grating_coupler_array as grating_coupler_array
    from .grating_coupler_dual_pol import (
        grating_coupler_dual_pol as grating_coupler_dual_pol,
    )
    from .grating_coupler_elliptical import (
        grating_coupler_elliptical as grating_coupler_elliptical,
    )
    from .grating_coupler_elliptical import (
        grating_coupler_elliptical_te as grating_coupler_elliptical_te,
    )
    from .grating_coupler_elliptical import (
        grating_coupler_elliptical_tm as grating_coupler_elliptical_tm,
    )
    from .grating_coupler_elliptical_arbitrary import (
        grating_coupler_elliptical_arbitrary as grating_coupler_elliptical_arbitrary,
    )
    from .grating_coupler_elliptical_arbitrary import (
        grating_coupler_elliptical_uniform as grating_coupler_elliptical_uniform,
    )
    from .grating_coupler_elliptical_lumerical import (
        grating_coupler_elliptical_lumerical as grating_coupler_elliptical_lumerical,
    )
    from .grating_coupler_elliptical_lumerical import (
        grating_coupler_elliptical_lumerical_etch70 as grating_coupler_elliptical_lumerical_etch70,
    )
    from .grating_coupler_elliptical_trenches import (
        grating_coupler_elliptical_trenches as grating_coupler_elliptical_trenches,
    )
    from .grating_coupler_elliptical_trenches import (
        grating_coupler_te as grating_coupler_te,
    )
    from .grating_coupler_elliptical_trenches import (
        grating_coupler_tm as grating_coupler_tm,
    )
    from .grating_coupler_loss import grating_coupler_loss as grating_coupler_loss
    from .grating_coupler_rectangular import (
        grating_coupler_rectangular as grating_coupler_rectangular,
    )
    from .grating_coupler_rectangular_arbitrary import (
        grating_coupler_rectangular_arbitrary as grating_coupler_rectangular_arbitrary,
    )
    from .grating_coupler_tree import grating_coupler_tree as grating_coupler_tree

    def __getattr__(name: str) -> object: ...


_MODULES = ()

# fmt: off
_EXPORTS = {
    "grating_coupler_array": "grating_coupler_array",
    "grating_coupler_dual_pol": "grating_coupler_dual_pol",
    "grating_coupler_elliptical": "grating_coupler_elliptical",
    "grating_coupler_elliptical_arbitrary": "grating_coupler_elliptical_arbitrary",
    "grating_coupler_elliptical_lumerical": "grating_coupler_elliptical_lumerical",
    "grating_coupler_elliptical_lumerical_etch70": "grating_coupler_elliptical_lumerical",
    "grating_coupler_elliptical_te": "grating_coupler_elliptical",
    "grating_coupler_elliptical_tm": "grating_coupler_elliptical",
    "grating_coupler_elliptical_trenches": "grating_coupler_elliptical_trenches",
    "grating_coupler_elliptical_uniform": "grating_coupler_elliptical_arbitrary",
    "grating_coupler_loss": "grating_coupler_loss",
    "grating_coupler_rectangular": "grating_coupler_rectangular",
    "grating_coupler_rectangular_arbitrary": "grating_coupler_rectangular_arbitrary",
    "grating_coupler_te": "grating_coupler_elliptical_trenches",
    "grating_coupler_tm": "grating_coupler_elliptical_trenches",
    "grating_coupler_tree": "grating_coupler_tree",
}
# fmt: on

if not TYPE_CHECKING:

    @_lazy_package
    def __getattr__(name: str) -> object:
        return _lazy_getattr(__name__, globals(), _EXPORTS, _MODULES, name)


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_EXPORTS) | set(_MODULES))


__all__ = [*_EXPORTS]
