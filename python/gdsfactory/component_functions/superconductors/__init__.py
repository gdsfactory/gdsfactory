"""Superconductors component factories."""

from __future__ import annotations

from typing import TYPE_CHECKING

from gdsfactory._lazy import _lazy_getattr, _lazy_package

if TYPE_CHECKING:
    from .hline import hline as hline
    from .optimal_90deg import optimal_90deg as optimal_90deg
    from .optimal_hairpin import optimal_hairpin as optimal_hairpin
    from .optimal_step import optimal_step as optimal_step
    from .snspd import snspd as snspd
    from .ytron import ytron_round as ytron_round

    def __getattr__(name: str) -> object: ...


_MODULES = ()

# fmt: off
_EXPORTS = {
    "hline": "hline",
    "optimal_90deg": "optimal_90deg",
    "optimal_hairpin": "optimal_hairpin",
    "optimal_step": "optimal_step",
    "snspd": "snspd",
    "ytron_round": "ytron",
}
# fmt: on

if not TYPE_CHECKING:

    @_lazy_package
    def __getattr__(name: str) -> object:
        return _lazy_getattr(__name__, globals(), _EXPORTS, _MODULES, name)


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_EXPORTS) | set(_MODULES))


__all__ = [*_EXPORTS]
