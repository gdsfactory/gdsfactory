import pytest

import gdsfactory as gf


@pytest.mark.accepted_divergence(
    "`Route.length` is the routed `gf.Spine`'s polyline length in microns (gdsfactory10"
    " routes return a Spine, `specs/gdsf-python.md`); gdsfactory's route length"
    " is `Route.route_length`, which equals the placed cells' summed "
    "`info[\"length\"]` here (170.405 µm at radius 20, 171.087 at 50)"
)
@pytest.mark.parametrize("radius", [20.0, 50.0])
def test_radius_override_reaches_the_target(radius: float) -> None:
    xs = gf.cross_section.strip()
    c = gf.Component()
    start = c.add_port("start", center=(0, 0), orientation=0, cross_section=xs)
    end = c.add_port("end", center=(150, 80), orientation=210, cross_section=xs)
    route = gf.routing.route_dubins(c, start, end, xs, radius=radius)
    last = route.instances[-1].ports["o2"]
    assert last.center == pytest.approx(end.center, abs=0.002)
    assert last.orientation == pytest.approx((end.orientation + 180) % 360)
    for instance in route.instances:
        if "radius" in instance.cell.info:
            assert instance.cell.info["radius"] == radius
    assert route.length == pytest.approx(
        sum(instance.cell.info["length"] for instance in route.instances), abs=0.002
    )
    assert xs.radius_min == 3.5
