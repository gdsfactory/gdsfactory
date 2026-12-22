"""Dies component factories."""

from __future__ import annotations

from typing import TYPE_CHECKING

from gdsfactory._lazy import _lazy_getattr, _lazy_package

if TYPE_CHECKING:
    from .align import add_frame as add_frame
    from .align import align_wafer as align_wafer
    from .die import die as die
    from .die_frame_with_pads import die_frame as die_frame
    from .die_frame_with_pads import die_frame_phix as die_frame_phix
    from .die_frame_with_pads import die_frame_phix_dc as die_frame_phix_dc
    from .die_frame_with_pads import die_frame_phix_rf as die_frame_phix_rf
    from .die_frame_with_pads import die_frame_rf as die_frame_rf
    from .die_frame_with_pads import die_frame_with_pads as die_frame_with_pads
    from .die_with_pads import die_with_pads as die_with_pads
    from .seal_ring import seal_ring as seal_ring
    from .seal_ring import seal_ring_segmented as seal_ring_segmented
    from .wafer import wafer as wafer

    def __getattr__(name: str) -> object: ...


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
