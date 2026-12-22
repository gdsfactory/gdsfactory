"""Dies component factories."""

from __future__ import annotations

from typing import TYPE_CHECKING

from gdsfactory._lazy import _lazy_getattr, _lazy_package

if TYPE_CHECKING:
    from gdsfactory._cell import _Cell

    def __getattr__(name: str) -> _Cell[...]: ...


_MODULES = ()

# fmt: off
_EXPORTS = {
    "add_frame": "align",
    "align_wafer": "align",
    "die": "die",
    "die_frame": "die_frame_with_pads",
    "die_frame_phix": "die_frame_with_pads",
    "die_frame_phix_dc": "die_frame_with_pads",
    "die_frame_phix_rf": "die_frame_with_pads",
    "die_frame_rf": "die_frame_with_pads",
    "die_frame_with_pads": "die_frame_with_pads",
    "die_with_pads": "die_with_pads",
    "seal_ring": "seal_ring",
    "seal_ring_segmented": "seal_ring",
    "wafer": "wafer",
}
# fmt: on

if not TYPE_CHECKING:

    @_lazy_package
    def __getattr__(name: str) -> object:
        return _lazy_getattr(__name__, globals(), _EXPORTS, _MODULES, name)


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_EXPORTS) | set(_MODULES))


__all__ = [*_EXPORTS]
