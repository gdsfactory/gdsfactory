"""`gf.routing.add_edge_couplers`: every port reaches its own coupler on a facet."""

from __future__ import annotations

from typing import Literal

import gdsfactory as gf
import pytest

WG = (1, 0)
Side = tuple[float, ...]
Facet = Literal["west", "east"]


@gf.cell
def device(
    size: tuple[float, float] = (80.0, 40.0),
    west: Side = (),
    east: Side = (),
    north: Side = (),
    south: Side = (),
    width: float = 0.5,
) -> gf.Component:
    """A block with ports `w0`, `e0`, ... and nothing on the waveguide layer."""
    c = gf.Component()
    x, y = size[0] / 2, size[1] / 2
    c.add_polygon([(-x, -y), (x, -y), (x, y), (-x, y)], layer=(2, 0))
    sides = {
        "w": [((-x, p), 180) for p in west],
        "e": [((x, p), 0) for p in east],
        "n": [((p, y), 90) for p in north],
        "s": [((p, -y), 270) for p in south],
    }
    for side, places in sides.items():
        for i, (center, orientation) in enumerate(places):
            c.add_port(
                f"{side}{i}",
                center=center,
                width=width,
                orientation=orientation,
                layer=WG,
                port_type="optical",
            )
    return c


def _routes(c: gf.Component) -> list[list[gf.Instance]]:
    """The placed coupler and route cells of each port.

    Each port's coupler is placed right before the route to it.
    """
    groups: list[list[gf.Instance]] = []
    for instance in list(c.insts)[1:]:
        if instance.cell.name.startswith("edge_coupler"):
            groups.append([])
        groups[-1].append(instance)
    return groups


def _at(instances: list[gf.Instance], port: gf.Port) -> bool:
    return any(
        other.center == pytest.approx(port.center, abs=2e-3)
        for instance in instances
        for other in instance.ports
    )


def _grown_area(instances: list[gf.Instance], distance: float) -> float:
    """The waveguide area of `instances` once every edge moves out by `distance`."""
    shape = gf.Component()
    for instance in instances:
        for polygon in instance.to_component().polygons(WG):
            shape.add_polygon(polygon, layer=WG)
    shape.offset(WG, distance, flatten=True)
    return shape.area(WG)


def _check(c: gf.Component, separation: float = 5.0) -> None:
    """Each device port runs to the facet port of its name, clear of the rest."""
    device = list(c.insts)[0]
    routes = _routes(c)
    reached = {}
    for coupler, *route in routes:
        (start,) = [port for port in device.ports if _at(route or [coupler], port)]
        (end,) = [port for port in c.ports if _at([coupler], port)]
        reached[start.name] = end.name
    assert reached == {port.name: port.name for port in device.ports}

    # Growing every route by just under half the separation joins none of them.
    grow = separation / 2 - 0.005
    apart = sum(_grown_area(route, grow) for route in routes)
    together = _grown_area([i for route in routes for i in route], grow)
    assert together == pytest.approx(apart, abs=1e-3)

    # The routes and the couplers stay clear of the device, but for the ports.
    (x0, y0), (x1, y1) = device.bbox
    for route in routes:
        for instance in route:
            assert (
                instance.xmin >= x1 - 1e-3
                or instance.xmax <= x0 + 1e-3
                or instance.ymin >= y1 - 1e-3
                or instance.ymax <= y0 + 1e-3
            )


def test_one_port_per_facet_runs_straight() -> None:
    c = gf.routing.add_edge_couplers(gf.components.straight(length=20), width=500)
    assert {port.name: port.center for port in c.ports} == {
        "o1": (-250.0, 0.0),
        "o2": (250.0, 0.0),
    }
    assert [port.orientation for port in c.ports] == [180.0, 0.0]
    assert not [i for i in c.insts if "bend" in i.cell.name]
    _check(c)


def test_off_centre_port_still_runs_straight() -> None:
    c = gf.routing.add_edge_couplers(device(west=(13.0,), east=(-4.0,)), width=500)
    assert c.ports["w0"].center == (-250.0, 13.0)
    assert c.ports["e0"].center == (250.0, -4.0)
    _check(c)


@pytest.mark.parametrize("pitch", [30.0, 50.0, 127.0])
@pytest.mark.parametrize("n", [2, 3, 4, 5])
def test_fans_out_to_the_pitch(n: int, pitch: float) -> None:
    ys = tuple(6.0 * i - 15 for i in range(n))
    c = gf.routing.add_edge_couplers(
        device(west=ys, east=ys[:2]), width=800, pitch=pitch
    )
    for side, x, count in (("w", -400.0, n), ("e", 400.0, 2)):
        ends = [c.ports[f"{side}{i}"] for i in range(count)]
        assert [port.x for port in ends] == [x] * count
        steps = [b.y - a.y for a, b in zip(ends, ends[1:])]
        assert steps == pytest.approx([pitch] * (count - 1))
    _check(c)


def test_row_moves_when_a_jog_is_too_short_for_two_bends() -> None:
    """21.41 um apart and 50 um pitch: centred couplers sit 14.3 um beside the
    ports, less than two 10 um bends take."""
    c = gf.routing.add_edge_couplers(gf.components.ring_double(), width=600, pitch=50)
    assert c.ports["o3"].y - c.ports["o1"].y == pytest.approx(50)
    _check(c)


@pytest.mark.parametrize("facet", ["west", "east"])
@pytest.mark.parametrize(
    ("west", "east", "north", "south"),
    [
        ((0.0,), (0.0,), (), ()),
        ((-6.0, 6.0), (-12.0, -3.0, 6.0), (), ()),
        ((), (), (-20.0, 0.0, 20.0), (-7.0, 7.0)),
        ((0.0,), (-9.0, 9.0), (3.0,), (-3.0,)),
    ],
)
def test_leads_every_port_to_one_facet(
    west: Side, east: Side, north: Side, south: Side, facet: Facet
) -> None:
    c = gf.routing.add_edge_couplers(
        device(west=west, east=east, north=north, south=south),
        width=700,
        pitch=60,
        separation=4.0,
        facet=facet,
    )
    sign = 1 if facet == "east" else -1
    assert {port.x for port in c.ports} == {sign * 350.0}
    ys = sorted(port.y for port in c.ports)
    assert [b - a for a, b in zip(ys, ys[1:])] == pytest.approx([60.0] * (len(ys) - 1))
    _check(c, separation=4.0)


def test_lane_around_the_device_keeps_off_its_corners() -> None:
    """A bend cuts its corner, so a lane that only cleared the two edges would
    run over the corner between them."""
    c = gf.routing.add_edge_couplers(
        device(size=(151.3, 90.0), west=(-24.0, 0.0, 6.0, 30.0)),
        width=500,
        pitch=20,
        separation=2.0,
        facet="east",
    )
    grown = c.extract([WG])
    grown.offset(WG, 1.99, flatten=True)
    block = gf.Component()
    block.add_polygon(
        # Inside the west edge, where the ports are.
        [(-73, -45), (75.65, -45), (75.65, 45), (-73, 45)],
        layer=WG,
    )
    overlap = gf.boolean(grown, block, "and", layer=WG)
    assert overlap.area(WG) == 0


@pytest.mark.parametrize("facet", [None, "west", "east"])
def test_ports_between_grid_points(facet: Facet | None) -> None:
    """The corners next to such a port are on the grid, the port is not."""
    dev = (
        device(size=(80.001, 40.001), west=(0.0005, 21.4105), east=(-6.0, 6.0))
        if facet is None
        else device(
            size=(80.001, 40.001),
            west=(0.0,),
            east=(1.0,),
            north=(-3.0,),
            south=(5.0,),
        )
    )
    c = gf.routing.add_edge_couplers(dev, width=700, pitch=50, facet=facet)
    _check(c)


@pytest.mark.parametrize("orientation", [0, 90, 180, 270])
def test_coupler_may_be_drawn_in_any_direction(orientation: int) -> None:
    @gf.cell
    def edge_coupler_custom(orientation: int) -> gf.Component:
        c = gf.Component()
        ref = c << gf.components.taper(length=50, width1=0.5, width2=0.2)
        ref.rotate(orientation)
        c.add_port("chip", port=ref.ports["o1"])
        c.add_port("tip", port=ref.ports["o2"])
        return c

    c = gf.routing.add_edge_couplers(
        device(west=(0.0,), east=(-6.0, 6.0)),
        edge_coupler_custom(orientation),
        width=400,
        edge_coupler_port_name="chip",
        edge_coupler_port_name_facet="tip",
    )
    assert [port.x for port in c.ports] == [-200.0, 200.0, 200.0]
    assert [port.orientation for port in c.ports] == [180.0, 0.0, 0.0]
    _check(c)


def test_selects_ports_and_keeps_the_rest() -> None:
    dev = gf.components.crossing()
    c = gf.routing.add_edge_couplers(dev, width=500, port_names=["o1", "o3"])
    assert sorted(abs(port.x) for port in c.ports if port.name in ("o1", "o3")) == [
        250.0,
        250.0,
    ]
    assert {port.name for port in c.ports} == {"o1", "o2", "o3", "o4"}
    assert len(_routes(c)) == 2

    heater = gf.components.straight_heater_metal(length=50)
    c = gf.routing.add_edge_couplers(heater, width=600)
    assert {port.name for port in c.ports} == {port.name for port in heater.ports}


def test_records_the_connections() -> None:
    c = gf.routing.add_edge_couplers(gf.components.mmi1x2(), width=600, pitch=50)
    netlist = c.get_netlist()
    assert len(netlist["ports"]) == 3
    couplers = [n for n, i in netlist["instances"].items() if "edge" in i["component"]]
    assert len(couplers) == 3


def test_raises_on_a_width_mismatch() -> None:
    with pytest.raises(ValueError, match="port 'w0'.* is 1 um wide"):
        gf.routing.add_edge_couplers(device(west=(0.0,), width=1.0))
    with pytest.raises(ValueError, match="port 'o1'.* is 0.5 um wide"):
        gf.routing.add_edge_couplers(
            device(west=(0.0,), width=1.0),
            cross_section=gf.cross_section.strip(width=1.0),
        )


@pytest.mark.parametrize("facet", [None, "east"])
def test_raises_without_room_and_names_the_width_that_fits(facet: Facet | None) -> None:
    dev = device(west=(-6.0, 0.0, 6.0, 12.0), east=(-6.0, 6.0))
    with pytest.raises(ValueError, match="leaves no room") as error:
        gf.routing.add_edge_couplers(dev, width=250, facet=facet)
    needed = float(str(error.value).split("it needs ")[1].split()[0])
    _check(gf.routing.add_edge_couplers(dev, width=needed, facet=facet))
    with pytest.raises(ValueError, match="leaves no room"):
        gf.routing.add_edge_couplers(dev, width=needed - 0.1, facet=facet)


def test_raises_on_ports_and_options_it_cannot_route() -> None:
    with pytest.raises(ValueError, match="'n0' faces neither facet"):
        gf.routing.add_edge_couplers(device(north=(0.0,)))
    with pytest.raises(ValueError, match="not one of"):
        gf.routing.add_edge_couplers(facet="north")  # ty: ignore[invalid-argument-type]
    with pytest.raises(ValueError, match="pitch = 4 um is smaller"):
        gf.routing.add_edge_couplers(device(west=(0.0, 9.0)), pitch=4)
    with pytest.raises(ValueError, match="no port 'missing'"):
        gf.routing.add_edge_couplers(edge_coupler_port_name_facet="missing")
    with pytest.raises(ValueError, match="no optical ports"):
        gf.routing.add_edge_couplers(device())


def test_respects_active_project_dbu() -> None:
    dbu = 0.005
    with gf.build(tech=gf.gpdk.TECH.copy(dbu=dbu)):
        dev = device(west=(-6.0, 0.0, 6.0), east=(-4.0, 4.0))
        c = gf.routing.add_edge_couplers(dev, width=600.01, pitch=50.005)
        _check(c)
        for port in c.ports:
            assert port.x / dbu == pytest.approx(round(port.x / dbu), abs=1e-6)
            assert port.y / dbu == pytest.approx(round(port.y / dbu), abs=1e-6)
            assert abs(port.x) == pytest.approx(300.005, abs=1e-6)

        with pytest.raises(ValueError, match="leaves no room") as error:
            gf.routing.add_edge_couplers(dev, width=250.0, facet="east")
        needed = float(str(error.value).split("it needs ")[1].split()[0])
        assert (needed / 2) / dbu == pytest.approx(round((needed / 2) / dbu), abs=1e-6)
        _check(gf.routing.add_edge_couplers(dev, width=needed, facet="east"))


def test_materializer_places_all_spines_in_one_batch() -> None:
    @gf.materializer(domain="optical", bend=gf.expr("radius"))
    def custom_waveguide(
        c: gf.Component, spines: list[gf.Spine], radius: float = 10.0
    ) -> None:
        gf.materialize.bends_and_straights(c, spines, radius=radius)

    dev = device(west=(-6.0, 6.0), east=(-6.0, 6.0))
    c = gf.routing.add_edge_couplers(
        dev,
        width=600,
        pitch=60,
        materializer=custom_waveguide.configure(radius=15.0),
    )
    assert {port.name for port in c.ports} == {"w0", "w1", "e0", "e1"}
    netlist = c.get_netlist()
    assert len(netlist["ports"]) == 4
    bends = [i for i in c.insts if "bend" in i.cell.name]
    assert bends
    assert all(i.cell.settings["radius"] == 15.0 for i in bends)

    batches: list[int] = []

    def batch_pass(comp: gf.Component, spines: list[gf.Spine]) -> None:
        batches.append(len(spines))
        gf.materialize.bends_and_straights(comp, spines, radius=10.0)

    gf.routing.add_edge_couplers(dev, width=600, pitch=60, materializer=batch_pass)
    assert batches == [4]


def test_materializer_respects_handed_and_zero_bend_properties() -> None:
    @gf.materializer(
        domain="optical", bend={"left": (18.0, 12.0), "right": (10.0, 10.0)}
    )
    def handed(c: gf.Component, spines: list[gf.Spine]) -> None:
        gf.materialize.bends_and_straights(c, spines, radius=18.0)

    c = gf.routing.add_edge_couplers(
        device(west=(-6.0, 6.0), east=(0.0,)),
        width=700,
        pitch=60,
        materializer=handed,
    )
    assert len(c.get_netlist()["ports"]) == 3

    @gf.materializer(domain="optical", bend=0.0)
    def poly(c: gf.Component, spines: list[gf.Spine]) -> list[gf.Spine]:
        return gf.materialize.place_extrude(c, spines)

    c_poly = gf.routing.add_edge_couplers(
        gf.components.mmi1x2(),
        width=500,
        pitch=30,
        materializer=poly,
    )
    assert {port.name for port in c_poly.ports} == {"o1", "o2", "o3"}
    assert c_poly.area(WG) > 0


def test_materializer_validation() -> None:
    @gf.materializer(domain="optical", bend=10.0)
    def mat(c: gf.Component, spines: list[gf.Spine]) -> None:
        gf.materialize.bends_and_straights(c, spines, radius=10.0)

    with pytest.raises(ValueError, match="either materializer or bend/straight"):
        gf.routing.add_edge_couplers(bend="bend_circular", materializer=mat)
    with pytest.raises(ValueError, match="either materializer or bend/straight"):
        gf.routing.add_edge_couplers(straight="straight", materializer=mat)
    with pytest.raises(TypeError, match="not a materializer"):
        gf.routing.add_edge_couplers(materializer=123)  # ty: ignore[invalid-argument-type]
