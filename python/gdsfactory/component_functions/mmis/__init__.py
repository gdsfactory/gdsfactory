"""Mmis component factories."""

from __future__ import annotations

from typing import TYPE_CHECKING

from gdsfactory._lazy import _lazy_getattr, _lazy_package

if TYPE_CHECKING:
    from .mmi import mmi as mmi
    from .mmi1x2 import mmi1x2 as mmi1x2
    from .mmi1x2_with_sbend import mmi1x2_with_sbend as mmi1x2_with_sbend
    from .mmi2x2 import mmi2x2 as mmi2x2
    from .mmi2x2_with_sbend import mmi2x2_with_sbend as mmi2x2_with_sbend
    from .mmi_90degree_hybrid import mmi_90degree_hybrid as mmi_90degree_hybrid
    from .mmi_tapered import mmi_tapered as mmi_tapered

    def __getattr__(name: str) -> object: ...


_MODULES = ()

# fmt: off
_EXPORTS = {
    "mmi": "mmi",
    "mmi1x2": "mmi1x2",
    "mmi1x2_with_sbend": "mmi1x2_with_sbend",
    "mmi2x2": "mmi2x2",
    "mmi2x2_with_sbend": "mmi2x2_with_sbend",
    "mmi_90degree_hybrid": "mmi_90degree_hybrid",
    "mmi_tapered": "mmi_tapered",
}
# fmt: on

if not TYPE_CHECKING:

    @_lazy_package
    def __getattr__(name: str) -> object:
        return _lazy_getattr(__name__, globals(), _EXPORTS, _MODULES, name)


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_EXPORTS) | set(_MODULES))


__all__ = [*_EXPORTS]
