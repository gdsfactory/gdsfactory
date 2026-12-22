"""wire_corner45 ends at its ports and is never narrower than its wire (#4954)."""

import math

import gdsfactory as gf
import pytest

Point = tuple[float, float]
CASES = [(10.0, None), (10.0, 2.0), (10.0, 2.5), (30.0, 10.0), (10.0, 20.0)]


def _outline(c: gf.Component) -> list[Point]:
    """The corner's single metal outline, closing point dropped."""
    (polygon,) = [
        points
        for polygons in c.get_polygons_points(by="tuple").values()
        for points in polygons
    ]
    pts = [(float(x), float(y)) for x, y in polygon]
    if len(pts) > 1 and pts[0] == pts[-1]:
        pts.pop()
    return pts


def _point_segment_distance(p: Point, a: Point, b: Point) -> float:
    """How far point `p` sits from segment `a`-`b`, projected and clamped onto it."""
    ax, ay = a
    dx, dy = b[0] - ax, b[1] - ay
    span = dx * dx + dy * dy
    if span == 0:
        return math.hypot(p[0] - ax, p[1] - ay)
    t = max(0.0, min(1.0, ((p[0] - ax) * dx + (p[1] - ay) * dy) / span))
    return math.hypot(p[0] - (ax + t * dx), p[1] - (ay + t * dy))


def _segment_distance(p: Point, q: Point, r: Point, s: Point) -> float:
    """How far segment `p`-`q` sits from segment `r`-`s`."""
    return min(
        _point_segment_distance(p, r, s),
        _point_segment_distance(q, r, s),
        _point_segment_distance(r, p, q),
        _point_segment_distance(s, p, q),
    )


@pytest.mark.parametrize(("radius", "width"), CASES)
def test_wire_corner45_is_never_narrower_than_its_wire(
    radius: float, width: float | None
) -> None:
    """No acute corner, and no neck a width check at the wire width would flag."""
    c = gf.components.wire_corner45(radius=radius, width=width)
    w = c.ports["e1"].width
    pts = _outline(c)
    edges = list(zip(pts, pts[1:] + pts[:1], strict=True))

    for index, q in enumerate(pts):
        p, s = pts[index - 1], pts[(index + 1) % len(pts)]
        u, v = (p[0] - q[0], p[1] - q[1]), (s[0] - q[0], s[1] - q[1])
        cosine = (u[0] * v[0] + u[1] * v[1]) / (math.hypot(*u) * math.hypot(*v))
        assert cosine < 0.01, (radius, width, index, q, cosine)

    for i, (p, q) in enumerate(edges):
        for j, (r, s) in enumerate(edges):
            if abs(i - j) <= 1 or {i, j} == {0, len(edges) - 1}:
                continue
            u, v = (q[0] - p[0], q[1] - p[1]), (s[0] - r[0], s[1] - r[1])
            if u[0] * v[0] + u[1] * v[1] >= 0:
                continue
            assert _segment_distance(p, q, r, s) >= w - 2e-3, (radius, width, i, j)


@pytest.mark.parametrize(("radius", "width"), CASES)
def test_wire_corner45_metal_ends_at_its_ports(
    radius: float, width: float | None
) -> None:
    """The metal stops at the port faces instead of reaching past them."""
    c = gf.components.wire_corner45(radius=radius, width=width)
    e1, e2 = c.ports["e1"], c.ports["e2"]
    w = e1.width
    pts = _outline(c)
    xmin = min(x for x, _ in pts)
    ymax = max(y for _, y in pts)

    assert xmin == pytest.approx(e1.center[0], abs=1e-3)
    assert ymax == pytest.approx(e2.center[1], abs=1e-3)
    assert sorted(y for x, y in pts if x == xmin) == pytest.approx(
        [e1.center[1] - w / 2, e1.center[1] + w / 2], abs=1e-3
    )
    assert sorted(x for x, y in pts if y == ymax) == pytest.approx(
        [e2.center[0] - w / 2, e2.center[0] + w / 2], abs=1e-3
    )

    d = round(math.sqrt(2) * w, 3)
    assert e1.center == pytest.approx((-d, 0), abs=1e-3)
    assert e2.center == pytest.approx((radius, radius + d), abs=1e-3)


def test_wire_corner45_length_is_its_centerline() -> None:
    """`info["length"]` traces the centerline: two stubs and the 45-degree run."""
    c = gf.components.wire_corner45()
    w = c.ports["e1"].width
    assert c.info["length"] == pytest.approx(
        math.sqrt(2) * 10 + (2 + math.sqrt(2) / 2) * w, abs=1e-3
    )
