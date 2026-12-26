from __future__ import annotations

import gdsfactory as gf
import pytest

OFFSET = gf.CrossSection(
    "road", [((1, 0), -0.4, 0.4), ((2, 0), 0.8, 1.6)], domain="optical"
)


def _ports(c: gf.Component) -> list[tuple[str, float, float, float, str, bool]]:
    return [
        (p.name, p.angle, p.width, round(p.y, 3), p.port_type, p.mirror)
        for p in c.ports
    ]


@pytest.mark.parametrize("length", [0.0, 0.0004])
@pytest.mark.parametrize("cross_section", ["strip", OFFSET])
def test_a_path_without_length_has_the_ports_of_a_longer_one(
    length: float, cross_section: str | gf.CrossSection
) -> None:
    ports = {0: ("in", "out"), 1: ("e1", "e2", "electrical")}
    for names in (None, ports if cross_section is OFFSET else None):
        point, drawn = (
            gf.path.straight(length=at).extrude(cross_section, ports=names)
            for at in (length, 5.0)
        )
        assert _ports(point) == _ports(drawn)
        assert not point.get_polygons_points(by="tuple")
        assert all(p.x == 0 for p in point.ports)


def test_the_ports_of_a_point_follow_its_heading() -> None:
    p = gf.path.straight(length=0)
    p.rotate(30)
    p.move((3, 4))
    c = p.extrude("strip")
    assert [p.center for p in c.ports] == [(3, 4), (3, 4)]
    assert [p.angle % 360 for p in c.ports] == pytest.approx([210, 30])
