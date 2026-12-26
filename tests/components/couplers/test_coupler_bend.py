"""Regression cases for curved buses beside all-angle bends."""

from functools import partial

import gdsfactory as gf
import pytest
import shapely


@pytest.mark.parametrize("coverage", [90.0, 90.0000001, 30.6375001])
def test_exit_near_a_sample_has_no_fold(coverage: float) -> None:
    c = gf.c.coupler_bend(coupling_angle_coverage=coverage, bend="bend_euler_all_angle")
    _, bus, _ = c.insts
    (outline,) = bus.cell.polygon_contours((1, 0), exact=True)
    assert shapely.Polygon(outline.exterior).is_valid
    assert bus.xsize < 11


def test_coupling_segment_round_trips() -> None:
    bend = partial(gf.c.bend_topic_all_angle, p=0.2)
    c = gf.c.coupler_bend(bend=bend)
    _, bus, _ = c.insts
    records = c.get_netlist()["instances"]
    (part,) = (
        v for v in records.values() if v["component"].endswith("._coupler_bend_outer")
    )
    rebuilt = gf.get_component(part["component"], settings=part["settings"])
    assert rebuilt["o2"].center == pytest.approx(bus["o2"].center, abs=1e-9)
    assert rebuilt.polygon_contours((1, 0)) == bus.cell.polygon_contours((1, 0))


def test_component_function_keeps_its_direct_call() -> None:
    from gdsfactory.component_functions import coupler_bend

    c = coupler_bend(bend="bend_topic_all_angle", coupling_angle_coverage=165)
    assert c["o3"].center == pytest.approx(
        gf.c.coupler_bend(bend="bend_topic_all_angle", coupling_angle_coverage=165)[
            "o3"
        ].center
    )


def test_parallel_bus_respects_the_radius_override() -> None:
    # The offset of the 10 um Euler quarter turn still has a local
    # radius below 8.5 um. The separate 10 um escape bend is allowed.
    xs = gf.cross_section.strip(radius_min=8.5)
    with pytest.raises(ValueError, match="min_bend_radius"):
        gf.c.coupler_bend(bend=gf.c.bend_euler_all_angle, cross_section_outer=xs)
    relaxed = partial(gf.c.bend_euler_all_angle, allow_min_radius_violation=True)
    c = gf.c.coupler_bend(bend=relaxed, cross_section_outer=xs)
    assert c["o3"].width == xs.width
    assert len(c.get_netlist()["nets"]) == 1


def test_coupler_bend_rejects_invalid_geometry() -> None:
    euler = gf.c.bend_euler_all_angle
    with pytest.raises(ValueError, match="coverage"):
        gf.c.coupler_bend(bend=euler, coupling_angle_coverage=200)
    with pytest.raises(ValueError, match="coupler_gap"):
        gf.c.coupler_bend(bend=euler, coupler_gap=0)
    with pytest.raises(ValueError, match="npoints"):
        gf.c.coupler_bend(bend=partial(gf.c.bend_topic_all_angle, npoints=10))
    with pytest.raises(ValueError, match="with_arc_floorplan"):
        gf.c.coupler_bend(bend=partial(euler, with_arc_floorplan=False))
    with pytest.raises(ValueError, match="closes on the database grid"):
        gf.c.coupler_bend(bend=euler, coupler_gap=0.0001)
    with pytest.raises(ValueError, match="too small"):
        gf.c.coupler_bend(bend=euler, coupling_angle_coverage=1e-9)
    with pytest.raises(ValueError, match="sampled quarter turn"):
        gf.c.coupler_bend(bend=partial(euler, p=0, npoints=2))
    with pytest.raises(ValueError, match="bend_output"):
        gf.c.coupler_bend(bend=euler, bend_output=gf.c.bend_modified_hermite180())
    with pytest.raises(ValueError, match="coupling widths"):
        wide = gf.cross_section.strip(width=0.9)
        gf.c.coupler_bend(bend=euler(cross_section=wide))


def test_coupler_bend_checks_the_designated_core() -> None:
    bend = "bend_topic_all_angle"
    bands = [((1, 0), -0.25, 0.25), ((2, 0), -0.2, 0.2)]
    multi = gf.CrossSection("multi", bands, core_bands=[0, 1], domain="optical")
    with pytest.raises(ValueError, match="one core"):
        gf.c.coupler_bend(bend=bend, cross_section_outer=multi)
    dual = gf.CrossSection(
        "dual", [bands[0], ((1, 0), 0.5, 0.6)], core_bands=[0], domain="optical"
    )
    with pytest.raises(ValueError, match="one coupling core outline"):
        gf.c.coupler_bend(bend=bend, cross_section_outer=dual)
    shifted = gf.CrossSection("shifted", [((1, 0), -0.15, 0.35)], domain="optical")
    with pytest.raises(ValueError, match="centred"):
        gf.c.coupler_bend(bend=bend, cross_section_outer=shifted)


@pytest.mark.parametrize("name", ["coupler_bend", "coupler_ring_bend"])
def test_output_bend_meets_a_bus_that_is_no_arc(name: str) -> None:
    bend = partial(gf.c.bend_euler, with_arc_floorplan=False)
    coupler = getattr(gf.c, name)(bend=bend)
    c = coupler if name == "coupler_bend" else coupler.insts[0].cell
    _, bus, output = c.insts
    assert output["o1"].center == pytest.approx(bus["o2"].center, abs=c.kcl.dbu)
    assert len(c.get_netlist()["nets"]) == 1


def test_output_bend_checks_non_arc_buses_too() -> None:
    with pytest.raises(ValueError, match="bend_output"):
        gf.c.coupler_bend(bend_output=gf.c.bend_modified_hermite180())


def test_output_bend_tolerance_follows_the_database_unit() -> None:
    bend = partial(gf.c.bend_euler, with_arc_floorplan=False)
    with gf.build(tech=gf.gpdk.TECH.copy(dbu=0.0005)):
        c = gf.c.coupler_bend(bend=bend)
        _, bus, output = c.insts
        assert output["o1"].center == pytest.approx(bus["o2"].center, abs=c.kcl.dbu)
