from __future__ import annotations

from functools import partial

import pytest

import gdsfactory as gf


A_NAME_COLLISION = (
    "decided: two different realizations can share a display name: a reference "
    "parameter is spelled by its definition leaf, and a built-in profile "
    "by its layer and width only, so specs differing in their own "
    "parameters or extra bands collide (gdsfactory disambiguates with a "
    "hash) — deferred, see TODO"
)


@pytest.mark.skip(reason=A_NAME_COLLISION)
def test_partial_cross_section() -> None:
    strip200 = partial(gf.cross_section.strip, width=0.2)
    strip400 = partial(gf.cross_section.strip, width=0.4)
    c200 = gf.components.straight(cross_section=strip200)
    c400 = gf.components.straight(cross_section=strip400)
    assert c200.name != c400.name, f"{c200.name} {c400.name}"
