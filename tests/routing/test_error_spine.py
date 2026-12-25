"""Planning failures never masquerade as geometry or reach PDK passes."""

from dataclasses import FrozenInstanceError

import gdsfactory as gf
import pytest
from gdsfactory._materializers import (
    UnplacedError,
    chain,
    place,
    place_all,
    place_extrude,
)


seen: list[list[gf.Spine]] = []


def test_mixed_batch_partial_and_checked() -> None:
    first = gf.Spine([(0, 0), (10, 0)], None, None)
    second = gf.Spine([(0, 5), (10, 5)], None, None)
    failure = gf.ErrorSpine(first.start, second.end, "no corridor")
    other = gf.ErrorSpine(second.start, first.end, "blocked port")
    assert not hasattr(failure, "points")
    with pytest.raises(FrozenInstanceError):
        setattr(failure, "message", "changed")
    batch = [first, failure, second, other]
    seen.clear()

    @gf.materializer
    def draw(c: gf.Component, spines: list[gf.Spine]) -> None:
        seen.append(spines)
        assert len(spines) == 2
        place_extrude(c, spines)

    configured = draw.configure()
    combined = chain(draw.place, configured.place)
    for checked in (draw, draw.place_all, configured, configured.place_all, gf.route):
        c = gf.Component()
        with pytest.raises(
            UnplacedError, match="(?s)pair 1: no corridor.*pair 3: blocked port"
        ):
            checked(c, batch)
        assert not c.get_polygons_points()
    with pytest.raises(UnplacedError, match="no corridor"):
        place_all(gf.Component(), combined, batch)
    assert not seen
    assert configured.place(gf.Component(), [failure]) == [failure]
    assert not seen
    for partial in (draw.place, configured.place, combined, place_extrude):
        c = gf.Component()
        left = partial(c, batch)
        assert len(left) == 2 and left[0] is failure and left[1] is other
        assert c.get_polygons_points()
    assert seen == [[first, second]] * 3


def test_partial_keeps_unclaimed_work_and_failure_for_retry() -> None:
    path = gf.Spine([(0, 0), (10, 0)], None, None)
    failure = gf.ErrorSpine(path.start, path.end, "blocked")
    assert place(gf.Component(), lambda c, work: work, [failure, path]) == [
        path,
        failure,
    ]
    with pytest.raises(UnplacedError, match="blocked"):
        gf.route(gf.Component(), failure)
