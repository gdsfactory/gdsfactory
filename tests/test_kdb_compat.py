"""The simple klayout value types are a compatibility tier.

`gf.kdb` returns the plain values gdsfactory10's APIs take for `Box`/`DBox`,
`Trans`/`DTrans`, `Point`/`DPoint` and `Polygon`/`DPolygon`; the engine types
still raise. Runs under `just python-test`.

"""

import pytest
from gdsfactory import kdb
from gdsfactory._removed import MigrationError


def test_value_types_return_plain_values() -> None:
    assert kdb.Point(1.2, 3.6) == (1, 3)
    assert kdb.DPoint(1.2, 3.6) == (1.2, 3.6)
    assert kdb.Box(0, 1, 10, 20) == (0, 1, 10, 20)
    assert kdb.DBox(0, 1, 1.5, 2.5) == (0.0, 1.0, 1.5, 2.5)
    assert kdb.Polygon([(0, 0), (1, 1)]) == [(0, 0), (1, 1)]
    assert kdb.DPolygon([(0.5, 0.5)]) == [(0.5, 0.5)]


def test_transforms_are_the_extension_trans() -> None:
    from gdsfactory._gdsf import Trans

    assert isinstance(kdb.Trans(0, False, 5.0, 6.0), Trans)
    assert isinstance(kdb.DTrans(90, True, 1.0, 2.0), Trans)
    assert isinstance(kdb.Trans(3, 4), Trans)
    moved = kdb.DTrans(90, True, 1.0, 2.0)
    assert (moved.disp.x, moved.disp.y) == (1.0, 2.0)
    assert (moved.angle, moved.mirror) == (90.0, True)


def test_the_engine_types_still_raise() -> None:
    for name in ("Region", "Layout", "Path"):
        with pytest.raises(MigrationError):
            getattr(kdb, name)
