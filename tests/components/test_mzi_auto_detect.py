"""`mzi(auto_detect_port_names=True)` must not depend on port iteration order.
`coupler_straight` iterates its ports as o1 o2 o4 o3, so its east ports come
bottom first.
"""

import gdsfactory as gf
import pytest


def _explicit(e1: str, e0: str, **kwargs: float) -> gf.Component:
    return gf.c.mzi(
        splitter="coupler_straight",
        combiner="coupler_straight",
        port_e1_splitter=e1,
        port_e0_splitter=e0,
        port_e1_combiner=e1,
        port_e0_combiner=e0,
        **kwargs,
    )


def _auto(**kwargs: float) -> gf.Component:
    return gf.c.mzi(
        splitter="coupler_straight",
        combiner="coupler_straight",
        auto_detect_port_names=True,
        **kwargs,
    )


@pytest.mark.parametrize("delta_length", [10.0, -10.0, 0.0])
def test_auto_detect_matches_explicit_top_first(delta_length: float) -> None:
    """o3 is the upper east port of coupler_straight, o4 the lower one."""
    auto = _auto(delta_length=delta_length)
    explicit = _explicit("o3", "o4", delta_length=delta_length)
    assert auto.bbox() == explicit.bbox()


def test_auto_detect_puts_delta_length_on_the_bottom_arm() -> None:
    auto = _auto(delta_length=10.0)
    explicit = _explicit("o3", "o4", delta_length=10.0)
    swapped = _explicit("o4", "o3", delta_length=10.0)
    # the arms swap if the ports are read in iteration order: the guard below
    # makes sure the two readings really differ, so the test can fail
    assert explicit.bbox() != swapped.bbox()
    assert auto.dbbox().bottom == pytest.approx(explicit.dbbox().bottom)
    assert auto.dbbox().top == pytest.approx(explicit.dbbox().top)
