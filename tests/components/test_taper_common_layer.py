"""A taper needs a layer that both of its cross-sections draw."""

from __future__ import annotations

import gdsfactory as gf
import pytest


def test_a_taper_without_a_common_layer_is_refused() -> None:
    with pytest.raises(ValueError, match="no common layers"):
        gf.components.taper_cross_section(
            cross_section1="strip", cross_section2="nitride"
        )
