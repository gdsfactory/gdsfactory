"""Vias component factories."""

from __future__ import annotations

from typing import TYPE_CHECKING

from gdsfactory._lazy import _lazy_getattr, _lazy_package

if TYPE_CHECKING:
    from .via import via as via
    from .via import via1 as via1
    from .via import via2 as via2
    from .via import via_circular as via_circular
    from .via import viac as viac
    from .via_chain import via_chain as via_chain
    from .via_corner import via_corner as via_corner
    from .via_stack import via_stack as via_stack
    from .via_stack import via_stack_corner45 as via_stack_corner45
    from .via_stack import via_stack_corner45_extended as via_stack_corner45_extended
    from .via_stack import via_stack_heater_m2 as via_stack_heater_m2
    from .via_stack import via_stack_heater_m3 as via_stack_heater_m3
    from .via_stack import (
        via_stack_heater_meander_doped as via_stack_heater_meander_doped,
    )
    from .via_stack import via_stack_heater_mtop as via_stack_heater_mtop
    from .via_stack import via_stack_heater_mtop_mini as via_stack_heater_mtop_mini
    from .via_stack import via_stack_heater_ring_pn as via_stack_heater_ring_pn
    from .via_stack import via_stack_m1_m3 as via_stack_m1_m3
    from .via_stack import via_stack_m1_mtop as via_stack_m1_mtop
    from .via_stack import via_stack_m2_m3 as via_stack_m2_m3
    from .via_stack import via_stack_npp_m1 as via_stack_npp_m1
    from .via_stack import via_stack_slab_m1 as via_stack_slab_m1
    from .via_stack import via_stack_slab_m1_horizontal as via_stack_slab_m1_horizontal
    from .via_stack import via_stack_slab_m2 as via_stack_slab_m2
    from .via_stack import via_stack_slab_m3 as via_stack_slab_m3
    from .via_stack import via_stack_slab_npp_m3 as via_stack_slab_npp_m3
    from .via_stack_with_offset import via_stack_with_offset as via_stack_with_offset
    from .via_stack_with_offset import (
        via_stack_with_offset_m1_m3 as via_stack_with_offset_m1_m3,
    )
    from .via_stack_with_offset import (
        via_stack_with_offset_ppp_m1 as via_stack_with_offset_ppp_m1,
    )

    def __getattr__(name: str) -> object: ...


_MODULES = ()

# fmt: off
_EXPORTS = {
    "via": "via",
    "via1": "via",
    "via2": "via",
    "via_chain": "via_chain",
    "via_circular": "via",
    "via_corner": "via_corner",
    "via_stack": "via_stack",
    "via_stack_corner45": "via_stack",
    "via_stack_corner45_extended": "via_stack",
    "via_stack_heater_m2": "via_stack",
    "via_stack_heater_m3": "via_stack",
    "via_stack_heater_meander_doped": "via_stack",
    "via_stack_heater_mtop": "via_stack",
    "via_stack_heater_mtop_mini": "via_stack",
    "via_stack_heater_ring_pn": "via_stack",
    "via_stack_m1_m3": "via_stack",
    "via_stack_m1_mtop": "via_stack",
    "via_stack_m2_m3": "via_stack",
    "via_stack_npp_m1": "via_stack",
    "via_stack_slab_m1": "via_stack",
    "via_stack_slab_m1_horizontal": "via_stack",
    "via_stack_slab_m2": "via_stack",
    "via_stack_slab_m3": "via_stack",
    "via_stack_slab_npp_m3": "via_stack",
    "via_stack_with_offset": "via_stack_with_offset",
    "via_stack_with_offset_m1_m3": "via_stack_with_offset",
    "via_stack_with_offset_ppp_m1": "via_stack_with_offset",
    "viac": "via",
}
# fmt: on

if not TYPE_CHECKING:

    @_lazy_package
    def __getattr__(name: str) -> object:
        return _lazy_getattr(__name__, globals(), _EXPORTS, _MODULES, name)


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_EXPORTS) | set(_MODULES))


__all__ = [*_EXPORTS]
