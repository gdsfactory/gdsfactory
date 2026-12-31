"""`gf.routing.add_fiber_array_group`: every port of a group gets its own grating."""

from __future__ import annotations

from typing import Literal

import gdsfactory as gf
import pytest

WG = (1, 0)
Side = tuple[float, ...]
Arrangement = Literal["row", "column"]
ARRANGEMENTS: tuple[Arrangement, ...] = ("row", "column")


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


def _at(instances: list[gf.Instance], port: gf.Port) -> bool:
    return any(
        other.center == pytest.approx(port.center, abs=2e-3)
        for instance in instances
        for other in instance.ports
    )


def _split(
    c: gf.Component, n: int
) -> tuple[list[gf.Instance], list[list[gf.Instance]], list[gf.Instance]]:
    """The `n` devices, the grating and route cells of each port, the loopback.

    Each port's grating is placed right before the route to it, and the two
    gratings of the loopback right before the loopback.
    """
    instances = list(c.insts)
    nets: list[list[gf.Instance]] = []
    for instance in instances[n:]:
        if instance.cell.name.startswith("grating_coupler"):
            nets.append([])
        nets[-1].append(instance)
    if "loopback1" not in [port.name for port in c.ports]:
        return instances[:n], nets, []
    return instances[:n], nets[:-2], [*nets[-2], *nets[-1]]


def _grown_area(instances: list[gf.Instance], distance: float) -> float:
    """The waveguide area of `instances` once every edge moves out by `distance`."""
    shape = gf.Component()
    for instance in instances:
        for polygon in instance.to_component().polygons(WG):
            shape.add_polygon(polygon, layer=WG)
    shape.offset(WG, distance, flatten=True)
    return shape.area(WG)


def _check(c: gf.Component, n: int, separation: float = 5.0) -> None:
    """Each device port runs to the fiber port of its name, clear of the rest."""
    devices, nets, loopback = _split(c, n)
    reached = {}
    order = []
    for net in nets:
        grating, *route = net
        ((owner, start),) = [
            (i, port)
            for i, ref in enumerate(devices)
            for port in ref.ports
            if _at(route, port)
        ]
        (end,) = [port for port in c.ports if _at([grating], port)]
        reached[f"{owner}_{start.name}"] = end.name
        order.append((end.x, owner))
    ports = [f"{i}_{port.name}" for i, ref in enumerate(devices) for port in ref.ports]
    assert reached == {name: name for name in ports}
    # The gratings follow the order of the components.
    owners = [owner for _, owner in sorted(order)]
    assert owners == sorted(owners)

    # Growing everything by just under half the separation joins none of it.
    nets = [*nets, loopback]
    grow = separation / 2 - 0.005
    apart = sum(_grown_area(net, grow) for net in nets if net)
    together = _grown_area([i for net in nets for i in net], grow)
    assert together == pytest.approx(apart, abs=1e-3)

    # Everything is `separation` away from the devices, but for the ports.
    routed = gf.Component()
    for net in nets:
        for instance in net:
            for polygon in instance.to_component().polygons(WG):
                routed.add_polygon(polygon, layer=WG)
    routed.offset(WG, separation - 0.005, flatten=True)
    blocks = gf.Component()
    for ref in devices:
        blocks.add_polygon(
            [
                (ref.xmin, ref.ymin),
                (ref.xmax, ref.ymin),
                (ref.xmax, ref.ymax),
                (ref.xmin, ref.ymax),
            ],
            layer=WG,
        )
        for port in ref.ports:
            # The start of the route, square to the edge of its device.
            size = 2 * separation + 0.5
            blank = gf.components.rectangle(
                size=(size, size), layer=(3, 0), centered=True
            )
            (blocks << blank).move(port.center)
    blocked = gf.boolean(blocks, blocks, "not", layer1=WG, layer2=(3, 0), layer=WG)
    overlap = gf.boolean(routed, blocked, "and", layer=WG)
    assert overlap.area(WG) == 0


GROUPS = {
    "rings": [gf.components.ring_double(gap=gap) for gap in (0.2, 0.25, 0.3)],
    "spirals": [gf.components.spiral(length=length) for length in (50, 100, 150, 200)],
    "mzis": [gf.components.mzi(delta_length=dl) for dl in (10, 20, 30)],
}


@pytest.mark.parametrize("arrangement", ARRANGEMENTS)
@pytest.mark.parametrize("group", GROUPS)
def test_groups_of_test_structures(group: str, arrangement: Arrangement) -> None:
    components = GROUPS[group]
    c = gf.routing.add_fiber_array_group(components, arrangement=arrangement)
    _, nets, loopback = _split(c, len(components))
    assert len(nets) == sum(len(component.ports) for component in components)
    assert loopback
    names = {f"{i}_{p.name}" for i, d in enumerate(components) for p in d.ports}
    assert {port.name for port in c.ports} == names | {"loopback1", "loopback2"}
    xs = sorted(port.x for port in c.ports)
    assert [b - a for a, b in zip(xs, xs[1:])] == pytest.approx([127.0] * (len(xs) - 1))
    assert len({port.y for port in c.ports}) == 1


@pytest.mark.parametrize("arrangement", ARRANGEMENTS)
@pytest.mark.parametrize(
    "devices",
    [
        [device(west=(0.0,), east=(0.0,))] * 3,
        [device(size=(s, 40), east=(-9.0, 0.0)) for s in (60.0, 200.0, 90.0)],
        [
            device(west=(-6.0, 6.0), east=(-12.0, -3.0, 6.0)),
            device(north=(-20.0, 0.0, 20.0), south=(-7.0, 7.0)),
            device(size=(50, 90), west=(0.0,), north=(3.0,), south=(-3.0,)),
        ],
        [device(south=(4.0,)), device(north=(4.0,)), device(west=(4.0,))],
    ],
)
def test_ports_on_any_side(
    devices: list[gf.Component], arrangement: Arrangement
) -> None:
    c = gf.routing.add_fiber_array_group(devices, arrangement=arrangement, pitch=80)
    _check(c, len(devices))


@pytest.mark.parametrize("arrangement", ARRANGEMENTS)
def test_large_bends_stay_off_the_neighbours(arrangement: Arrangement) -> None:
    """A bend cuts its corner, here by more than `spacing`."""
    devices = [
        device(size=(90, 151.3), west=(-24.0, 0.0), north=(5.0,)),
        device(size=(200, 151.3), west=(-24.0, 0.0), east=(0.0,)),
    ]
    c = gf.routing.add_fiber_array_group(
        devices,
        arrangement=arrangement,
        spacing=2,
        separation=2,
        radius=50,
        pitch=250,
    )
    _check(c, 2, separation=2)


@pytest.mark.parametrize("arrangement", ARRANGEMENTS)
def test_ports_between_grid_points(arrangement: Arrangement) -> None:
    """The corners next to such a port are on the grid, the port is not."""
    devices = [
        device(size=(80.001, 40.001), west=(0.0,), east=(1.0,), south=(5.0,)),
        device(size=(90.003, 50.003), north=(-3.0,), east=(0.0,)),
    ]
    c = gf.routing.add_fiber_array_group(devices, arrangement=arrangement)
    _check(c, 2)


def test_loopback_options() -> None:
    group = [gf.components.straight(length=20)] * 2
    inside = gf.routing.add_fiber_array_group(group)
    outside = gf.routing.add_fiber_array_group(group, with_loopback_inside=False)
    without = gf.routing.add_fiber_array_group(group, with_loopback=False)
    assert outside.xsize > inside.xsize > without.xsize
    assert [p.name for p in without.ports] == ["0_o1", "0_o2", "1_o1", "1_o2"]
    devices = [device(west=(0.0,), east=(0.0,))] * 2
    for c in (
        gf.routing.add_fiber_array_group(devices, with_loopback_inside=False),
        gf.routing.add_fiber_array_group(devices, with_loopback=False),
    ):
        _check(c, 2)


def test_loopback_passes_under_a_group_wider_than_its_array() -> None:
    devices = [device(size=(900, 30), west=(0.0,)), device(size=(900, 30), east=(0.0,))]
    c = gf.routing.add_fiber_array_group(devices, pitch=60)
    assert c.ports["loopback1"].x > c.xmin + 100
    _check(c, 2)


@pytest.mark.parametrize("orientation", [0, 90, 180, 270])
def test_grating_may_be_drawn_in_any_direction(orientation: int) -> None:
    @gf.cell
    def grating_coupler_custom(orientation: int) -> gf.Component:
        c = gf.Component()
        ref = c << gf.components.taper(length=30, width1=0.5, width2=10)
        ref.rotate(orientation)
        c.add_port("chip", port=ref.ports["o1"])
        c.add_port("fiber", port=ref.ports["o2"])
        return c

    devices = [device(west=(0.0,), east=(0.0,))] * 2
    c = gf.routing.add_fiber_array_group(
        devices,
        grating_coupler_custom(orientation),
        gc_port_name="chip",
        gc_port_name_fiber="fiber",
        pitch=50,
    )
    assert {port.orientation for port in c.ports} == {270.0}
    _check(c, 2)


def test_selects_ports_and_keeps_the_rest() -> None:
    heater = gf.components.straight_heater_metal(length=50)
    c = gf.routing.add_fiber_array_group([heater, heater])
    names = {f"{i}_{port.name}" for i in range(2) for port in heater.ports}
    assert {port.name for port in c.ports} == names | {"loopback1", "loopback2"}
    assert len(_split(c, 2)[1]) == 4

    c = gf.routing.add_fiber_array_group(
        [gf.components.mmi1x2()] * 2,
        select_ports=lambda ports: [port for port in ports if port.name != "o3"],
    )
    assert len(_split(c, 2)[1]) == 4
    assert c.ports["0_o3"].y > c.ports["0_o2"].y


def test_records_the_connections() -> None:
    c = gf.routing.add_fiber_array_group([gf.components.mmi1x2()] * 2)
    netlist = c.get_netlist()
    assert len(netlist["ports"]) == 8
    gratings = [i for i in netlist["instances"].values() if "grating" in i["component"]]
    assert len(gratings) == 8


def test_raises_on_what_it_cannot_route() -> None:
    group = [gf.components.straight(length=20)] * 2
    array = gf.routing.add_fiber_array_group
    with pytest.raises(ValueError, match="components is empty"):
        array([])
    with pytest.raises(ValueError, match="not one of"):
        array(group, arrangement="grid")  # ty: ignore[invalid-argument-type]
    with pytest.raises(ValueError, match="no optical ports"):
        array([*group, device()])
    with pytest.raises(ValueError, match="no port 'missing'"):
        array(group, gc_port_name_fiber="missing")
    with pytest.raises(ValueError, match="port 'w0'.* is 1 um wide"):
        array([*group, device(west=(0.0,), width=1.0)])
    with pytest.raises(ValueError, match="port 'o1'.* is 0.5 um wide"):
        array(
            [device(west=(0.0,), width=1.0)],
            cross_section=gf.cross_section.strip(width=1.0),
        )
    with pytest.raises(ValueError, match="multiples of 90 degrees"):
        array([gf.components.bend_circular(angle=30)])


@pytest.mark.parametrize("inside", [True, False, None])
def test_raises_on_a_small_pitch_and_names_the_one_that_fits(
    inside: bool | None,
) -> None:
    devices = [device(west=(0.0, 9.0), east=(0.0,))] * 2

    def array(pitch: float) -> gf.Component:
        return gf.routing.add_fiber_array_group(
            devices,
            pitch=pitch,
            with_loopback=inside is not None,
            with_loopback_inside=bool(inside),
        )

    with pytest.raises(ValueError, match="pitch = 10 um is smaller") as error:
        array(10)
    needed = float(str(error.value).split("than the ")[1].split()[0])
    # Without a loopback between them the gratings themselves may touch. The
    # sharp corners of a grating grow by more than the distance, hence the 3 um.
    _check(array(needed if inside else needed + 5), 2, separation=3)
    with pytest.raises(ValueError, match="is smaller"):
        array(needed - 0.1)


@pytest.mark.parametrize("arrangement", ARRANGEMENTS)
def test_respects_active_project_dbu(arrangement: Arrangement) -> None:
    dbu = 0.005
    with gf.build(tech=gf.gpdk.TECH.copy(dbu=dbu)):
        devices = [device(west=(-6.0, 6.0), east=(0.0,))] * 2
        c = gf.routing.add_fiber_array_group(
            devices, arrangement=arrangement, pitch=127.005
        )
        _check(c, 2)
        for port in c.ports:
            assert port.x / dbu == pytest.approx(round(port.x / dbu), abs=1e-6)
            assert port.y / dbu == pytest.approx(round(port.y / dbu), abs=1e-6)

        with pytest.raises(ValueError, match="pitch = 10 um is smaller") as error:
            gf.routing.add_fiber_array_group(
                devices, arrangement=arrangement, pitch=10.0
            )
        needed = float(str(error.value).split("than the ")[1].split()[0])
        assert needed / dbu == pytest.approx(round(needed / dbu), abs=1e-6)
        _check(
            gf.routing.add_fiber_array_group(
                devices, arrangement=arrangement, pitch=needed
            ),
            2,
            separation=3,
        )


@pytest.mark.parametrize("arrangement", ARRANGEMENTS)
def test_materializer_places_all_spines_including_loopback_in_one_batch(
    arrangement: Arrangement,
) -> None:
    @gf.materializer(domain="optical", bend=gf.expr("radius"))
    def custom_waveguide(
        c: gf.Component, spines: list[gf.Spine], radius: float = 10.0
    ) -> None:
        gf.materialize.bends_and_straights(c, spines, radius=radius)

    devices = [device(west=(-6.0, 6.0), east=(0.0,))] * 2
    c = gf.routing.add_fiber_array_group(
        devices,
        arrangement=arrangement,
        materializer=custom_waveguide.configure(radius=15.0),
    )
    netlist = c.get_netlist()
    assert len(netlist["ports"]) == 8
    bends = [i for i in c.insts if "bend" in i.cell.name]
    assert bends
    assert all(i.cell.settings["radius"] == 15.0 for i in bends)

    batches: list[int] = []

    def batch_pass(comp: gf.Component, spines: list[gf.Spine]) -> None:
        batches.append(len(spines))
        gf.materialize.bends_and_straights(comp, spines, radius=10.0)

    gf.routing.add_fiber_array_group(
        devices, arrangement=arrangement, materializer=batch_pass
    )
    # 2 devices * 3 ports + 1 loopback = 7 spines in a single materializer call.
    assert batches == [7]


def test_materializer_zero_bend_polygon_sweep_and_validation() -> None:
    @gf.materializer(domain="optical", bend=0.0)
    def poly(c: gf.Component, spines: list[gf.Spine]) -> list[gf.Spine]:
        return gf.materialize.place_extrude(c, spines)

    devices = [gf.components.straight(length=20)] * 2
    c = gf.routing.add_fiber_array_group(devices, materializer=poly)
    assert {port.name for port in c.ports} == {
        "0_o1",
        "0_o2",
        "1_o1",
        "1_o2",
        "loopback1",
        "loopback2",
    }
    assert c.area(WG) > 0

    with pytest.raises(ValueError, match="either materializer or bend/straight"):
        gf.routing.add_fiber_array_group(
            devices, bend="bend_circular", materializer=poly
        )
    with pytest.raises(ValueError, match="either materializer or bend/straight"):
        gf.routing.add_fiber_array_group(
            devices, straight="straight", materializer=poly
        )
    with pytest.raises(TypeError, match="not a materializer"):
        gf.routing.add_fiber_array_group(devices, materializer=123)  # ty: ignore[invalid-argument-type]
