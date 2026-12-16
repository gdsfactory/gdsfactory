import gdsfactory as gf
import pytest


@gf.cell
def _bend_with_profile_radius(
    radius: float | None = None,
    angle: float = 90,
    cross_section: gf.typings.CrossSectionSpec = "strip",
) -> gf.Component:
    """A bend whose radius defaults to None, meaning the profile's (gdsfactory 9's convention)."""
    return gf.c.bend_euler(
        radius=radius or 10.0, angle=angle, cross_section=cross_section
    )


@pytest.mark.parametrize("factory", [gf.c.bend_euler, gf.c.bend_circular])
def test_a_bend_reports_its_radius(factory) -> None:  # noqa: ANN001
    assert factory(radius=7.5).info["radius"] == pytest.approx(7.5)


def test_mzi_reads_the_radius_a_bend_reports() -> None:
    """`mzi` used the bend's `radius` argument, which is None for this bend."""
    reference = gf.c.mzi()
    c = gf.c.mzi(bend=_bend_with_profile_radius)
    assert c.xsize == pytest.approx(reference.xsize)


@gf.cell
def _bend_without_a_radius(
    angle: float = 90,
    cross_section: gf.typings.CrossSectionSpec = "strip",
) -> gf.Component:
    """A bend that draws one but reports neither a radius nor one to read."""
    bend = gf.c.bend_euler(angle=angle, cross_section=cross_section)
    c = gf.Component()
    c.add_ports((c << bend).ports)
    return c


def test_mzi_rejects_a_bend_that_reports_no_radius() -> None:
    """There is nothing to space the combiner off, so say so."""
    with pytest.raises(ValueError, match="radius"):
        gf.c.mzi(bend=_bend_without_a_radius)
