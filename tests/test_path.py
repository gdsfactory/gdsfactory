"""`gdsfactory.path.Path` connects with `+=`, as gdsfactory's does."""

from __future__ import annotations

from gdsfactory import path


def test_path_iadd_connects_in_place() -> None:
    p = path.Path()
    original = id(p)

    p += path.straight(length=5)
    p += path.arc(angle=90, radius=5)

    assert id(p) == original, "`+=` mutates the path, as gdsfactory's does"
    assert len(p.points) > 2
    assert p.end_angle == 90
