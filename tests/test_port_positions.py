"""A live port carries a physical pose, not just a grid point."""

import gdsfactory as gf
import pytest


def _port() -> gf.Port:
    c = gf.Component()
    return c.add_port(
        "contact",
        center=(1.0004, -0.0004),
        orientation=71.25,
        width=0.6,
        layer=(14, 2),
        port_type="electrical",
        info={"pad": 3},
        mirror=True,
    )


def test_detached_copy_inherits_the_pose() -> None:
    p = _port()
    copy = gf.Port(port=p)
    assert copy.center == p.center
    assert copy.orientation == p.orientation
    assert copy.mirror
    assert copy.domain == "electrical"
    assert copy.info == p.info
    assert copy.info["pad"] == 3
    assert copy.name == "contact"
    assert copy.layer == (14, 2)


def test_explicit_zero_pose_overrides_do_not_reset_other_coordinates() -> None:
    p = _port()
    translated = gf.Port(port=p, center=(0, 0))
    assert translated.center == (0, 0)
    assert translated.orientation == p.orientation
    rotated = gf.Port(port=p, orientation=0)
    assert rotated.center == p.center
    assert rotated.orientation == 0
    assert rotated.mirror
    plain = gf.Port(width=0.5, layer=(1, 0))
    assert plain.center == (0, 0)
    assert plain.orientation == 0


def test_translation_is_not_a_snap_to_grid() -> None:
    p = _port()
    assert p.moved(0, 0).center == p.center
    moved = p.moved(0.0004, -0.0004)
    assert moved.center == pytest.approx((1.0008, -0.0008), abs=1e-12)
    assert moved.moved(-0.0004, 0.0004).center == pytest.approx(p.center, abs=1e-12)
    assert moved.orientation == p.orientation
    assert moved.mirror
    parent = gf.Component()
    parent.add_port("new", port=moved)
    assert parent.ports["new"].center == moved.center
    assert p.center == (1.0004, -0.0004)


def test_translations_accumulate_before_rounding() -> None:
    p = gf.Port(width=0.5, layer=(1, 0))
    for _ in range(5):
        p = p.moved(0.0002, -0.0002)
    assert p.center == pytest.approx((0.001, -0.001), abs=1e-12)
    with pytest.raises(ValueError):
        p.moved(float("nan"), 0)
