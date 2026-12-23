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
