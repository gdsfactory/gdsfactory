"""Dies component factories."""

from .align import add_frame, align_wafer
from .die import die
from .die_frame_with_pads import (
    die_frame,
    die_frame_phix,
    die_frame_phix_dc,
    die_frame_phix_rf,
    die_frame_rf,
    die_frame_with_pads,
)
from .die_with_pads import die_with_pads
from .seal_ring import seal_ring, seal_ring_segmented
from .wafer import wafer

__all__ = [
    "add_frame",
    "align_wafer",
    "die",
    "die_frame",
    "die_frame_phix",
    "die_frame_phix_dc",
    "die_frame_phix_rf",
    "die_frame_rf",
    "die_frame_with_pads",
    "die_with_pads",
    "seal_ring",
    "seal_ring_segmented",
    "wafer",
]
