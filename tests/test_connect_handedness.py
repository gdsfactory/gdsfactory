"""Manual placement never reflects a device just because a port is mirrored."""

import gdsfactory as gf
import pytest


@pytest.mark.filterwarnings("ignore:Unconnected ports:UserWarning")
@pytest.mark.parametrize("source", ["o1", "o2"])
@pytest.mark.parametrize("target", ["o1", "o2"])
@pytest.mark.parametrize("moving_flipped", [False, True])
@pytest.mark.parametrize("fixed_flipped", [False, True])
def test_connect_asymmetric_ports(
    source: str, target: str, moving_flipped: bool, fixed_flipped: bool
) -> None:
    xs = gf.CrossSection(
        "road", [((1, 0), -0.4, 0.4), ((2, 0), 0.8, 1.6)], domain="optical"
    )
    road = gf.c.straight(length=5, cross_section=xs)
    c = gf.Component()
    fixed = c.add_ref(road, angle=90, reflection=fixed_flipped)
    moving = c.add_ref(road, 30, 20, angle=180, reflection=moving_flipped)
    # Facing ports look at the same stripe from opposite directions. This
    # is a toggle relative to the initial placement, not an absolute mirror.
    toggle = moving[source].mirror == fixed[target].mirror
    before = moving.origin, moving.angle, moving.mirrored
    with pytest.raises(ValueError, match=f"handedness.*mirror={toggle}"):
        moving.connect(source, fixed[target], mirror=not toggle)
    assert (moving.origin, moving.angle, moving.mirrored) == before
    assert not c.get_netlist()["nets"]

    if toggle:
        moving.connect(source, fixed[target], mirror=True)
    else:
        moving.connect(moving[source], fixed, target)
    assert moving.mirrored == (moving_flipped ^ toggle)
    assert fixed.mirrored == fixed_flipped
    assert moving[source].center == fixed[target].center
    assert moving[source].mirror != fixed[target].mirror
    assert len(c.get_netlist()["nets"]) == 1
    c.flatten(merge=True)
    polygons = c.get_polygons_points(by="tuple")
    assert [len(polygons[layer]) for layer in ((1, 0), (2, 0))] == [1, 1]


def test_connect_different_stacks_still_checks_only_the_core() -> None:
    core = ((1, 0), -0.25, 0.25)
    heated = gf.CrossSection("heated", [core, ((2, 0), 1, 2)], domain="optical")
    bare = gf.CrossSection("bare", [core], domain="optical")
    c = gf.Component()
    fixed = c << gf.c.straight(length=5, cross_section=heated)
    moving = c << gf.c.straight(length=5, cross_section=bare)
    moving.connect("o2", fixed["o1"])
    assert not moving.mirrored
    assert moving["o2"].center == fixed["o1"].center


def _offset_heater() -> gf.CrossSection:
    return gf.CrossSection(
        "road", [((1, 0), -0.4, 0.4), ((2, 0), 0.8, 1.6)], domain="optical"
    )


@pytest.mark.parametrize("cell", ["straight", "straight_all_angle"])
def test_zero_length_straight_has_the_ports_of_a_drawn_one(cell: str) -> None:
    xs = _offset_heater()
    empty, drawn = (
        gf.get_component(cell, length=length, cross_section=xs) for length in (0, 5)
    )
    assert [p.mirror for p in empty.ports] == [p.mirror for p in drawn.ports]

    symmetric = gf.get_component(cell, length=0, cross_section="strip")
    assert not any(p.mirror for p in symmetric.ports)


@pytest.mark.parametrize("length_x", [0.0, 2.0])
@pytest.mark.parametrize("length_y", [0.0, 4.0])
def test_ring_closes_on_an_asymmetric_profile(length_x: float, length_y: float) -> None:
    ring = gf.c.ring_asymmetric(
        length_x=length_x, length_y=length_y, cross_section=_offset_heater()
    ).dup()
    ring.flatten(merge=True)
    polygons = ring.get_polygons_points(by="tuple")
    assert [len(polygons[layer]) for layer in ((1, 0), (2, 0))] == [1, 1]


@pytest.mark.parametrize(
    "cell", ["coupler_straight", "coupler90", "coupler90circular", "coupler_ring"]
)
def test_coupler_ports_connect_as_the_guides_they_end(cell: str) -> None:
    xs = _offset_heater()
    device = gf.get_component(cell, cross_section=xs)
    road = gf.c.straight(length=5, cross_section=xs)
    for name in ("o1", "o4"):
        c = gf.Component()
        ref = c << device
        (c << road).connect("o1" if name == "o4" else "o2", ref[name])
        merged = c.dup()
        merged.flatten(merge=True)
        alone = device.dup()
        alone.flatten(merge=True)
        for layer in ((1, 0), (2, 0)):
            assert len(merged.get_polygons_points(by="tuple")[layer]) == len(
                alone.get_polygons_points(by="tuple")[layer]
            )


@pytest.mark.parametrize(
    "cell", ["coupler_straight", "coupler90", "coupler90circular", "coupler_ring"]
)
def test_coupler_ports_of_a_symmetric_profile_have_no_side(cell: str) -> None:
    device = gf.get_component(cell, cross_section="strip")
    assert not any(port.mirror for port in device.ports)
