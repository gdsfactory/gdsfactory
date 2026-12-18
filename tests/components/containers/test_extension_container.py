from __future__ import annotations

from pathlib import Path

import gdsfactory as gf
import numpy as np
import pytest
from gdsfactory.components.containers import extension
from gdsfactory.components.containers.extension import extend_ports, move_polar_rad_copy


def test_extend_ports_default() -> None:
    c = gf.c.mmi1x2(cross_section="rib")
    extended_c = extend_ports(component=c)
    assert len(extended_c.ports) > 0


@pytest.mark.parametrize("suffix", ["", "gds", "oas"])
def test_extend_ports_keeps_individual_domains(tmp_path: Path, suffix: str) -> None:
    c = gf.Component("terminals")
    c.add_port(
        "sense",
        center=(4, 6),
        orientation=270,
        width=2,
        layer=(8, 0),
        domain="electrical",
    )
    c.add_port(
        "light",
        center=(0, 1),
        orientation=45,
        width=0.4,
        layer=(3, 0),
        domain="optical",
    )
    if suffix == "gds":
        c = gf.import_gds(c.write_gds(tmp_path / "terminals.gds"))
    elif suffix == "oas":
        c = gf.import_oas(c.write_oas(tmp_path / "terminals.oas"))

    result = extend_ports(component=c, length=4, port_type=None)
    assert set(result.ports.names()) == {"sense", "light"}
    for name, domain in (("sense", "electrical"), ("light", "optical")):
        before, after = c[name], result[name]
        assert before.domain == after.domain == domain
        assert before.cross_section.bands() == after.cross_section.bands()
        assert before.orientation == after.orientation
        assert before.width == after.width
    assert result["sense"].center == (4, 2)
    assert result["light"].center == pytest.approx((8**0.5, 1 + 8**0.5))


def test_extension_keeps_legacy_type_and_metadata() -> None:
    c = gf.Component()
    c.add_port("probe", center=(0, 0), width=0.5, layer=(4, 0), domain="optical")
    c.set_port_info("probe", {"port_type": "vertical_te", "polarization": "TE"})
    extended = extend_ports(component=c, port_names=("probe",))
    assert extended["probe"].domain == "optical"
    assert extended["probe"].port_type == "vertical_te"
    assert extended["probe"].info == c["probe"].info


def test_extend_asymmetric_ports_twice() -> None:
    xs = gf.CrossSection(
        "offset", [((1, 0), -0.3, 0.3), ((7, 0), 1, 2)], domain="optical"
    )
    c = gf.c.straight(length=10, cross_section=xs)
    once = extend_ports(component=c, port_names=("o2",), length=2)
    twice = extend_ports(component=once, length=3)
    for component in (once, twice):
        for port in component.ports:
            assert port.mirror == c[port.name].mirror
            assert port.cross_section.bands() == xs.bands()
    # The offset band must remain on the same side at both joins.
    polygons = twice.get_polygons_points(by="tuple")[(7, 0)]
    assert {y for polygon in polygons for _, y in polygon} == {-1, -2}
    assert twice["o1"].center == (-3, 0)
    assert twice["o2"].center == (15, 0)


@pytest.mark.parametrize("names", [("o3",), ("o3", "o1"), ("o3", "o3")])
def test_extension_selection_does_not_renumber_positions(
    names: tuple[str, ...],
) -> None:
    source = gf.c.mmi1x2()
    result = extend_ports(component=source, port_names=names, length=7)
    assert list(result.ports.names()) == list(source.ports.names())
    assert len(result.insts) == 1 + len(set(names))
    for before, after in zip(source.ports, result.ports, strict=True):
        distance = 7 if before.name in names else 0
        x, y = before.center
        shift = -distance if before.orientation == 180 else distance
        assert after.center == pytest.approx((x + shift, y))


def test_extend_ports_with_extension() -> None:
    c0 = gf.c.straight(width=5)
    t = gf.components.taper(length=10, width1=5, width2=0.5)
    extended_c = extend_ports(component=c0, extension=t)
    assert len(extended_c.ports) > 0


def test_extend_ports_with_auto_taper() -> None:
    c0 = gf.c.straight(width=2.0)
    extended_c = extend_ports(component=c0, auto_taper=True, cross_section="strip")
    assert len(extended_c.ports) > 0
    tapers = [i for i in extended_c.insts if i.cell.name.startswith("taper")]
    assert len(tapers) == 2, [i.cell.name for i in extended_c.insts]


def test_extend_ports_with_custom_port_names() -> None:
    c0 = gf.c.straight(width=5)
    extended_c = extend_ports(component=c0, port_names=["o1", "o2"])
    assert len(extended_c.ports) > 0


@pytest.mark.parametrize("names", [None, ["o1"]])
@pytest.mark.parametrize("extras", [[], ["probe"]])
def test_extension_port_names_requires_explicit_composition(
    names: list[str] | None, extras: list[str]
) -> None:
    with pytest.raises(
        gf.MigrationError, match=r"extension_port_names.*connect.*add_port"
    ):
        extend_ports(port_names=names, extension_port_names=extras)


def test_extension_port_names_none_keeps_normal_extension() -> None:
    device = gf.c.straight(length=10)
    result = extend_ports(
        component=device, port_names=["o2"], extension_port_names=None
    )
    assert result["o1"].center == (0, 0)
    assert result["o2"].center == (15, 0)


def test_extend_ports_with_centered() -> None:
    c0 = gf.c.straight(width=5)
    extended_c = extend_ports(component=c0, centered=True)
    assert len(extended_c.ports) > 0


def test_extend_ports_with_allow_width_mismatch() -> None:
    c0 = gf.c.straight(width=5)
    t = gf.components.taper(length=10, width1=5, width2=0.5)
    extended_c = extend_ports(component=c0, extension=t, allow_width_mismatch=True)
    assert len(extended_c.ports) > 0


def test_extend_ports_with_custom_cross_section() -> None:
    c0 = gf.c.straight(width=0.5)
    extended_c = extend_ports(component=c0, cross_section="strip")
    assert len(extended_c.ports) > 0


def test_extend_ports_preserves_unregistered_multisection_cross_section() -> None:
    cross_section = gf.cross_section.cross_section(
        width=1.2,
        sections=(gf.Section(width=1.2, layer=(2, 0)),),
    )
    component = gf.c.straight(length=7, cross_section=cross_section)

    extended = extend_ports(component=component, length=3)

    for layer in ((1, 0), (2, 0)):
        polygons = extended.get_polygons_points(by="tuple")[layer]
        xs = [point[0] for polygon in polygons for point in polygon]
        assert min(xs) == pytest.approx(-3)
        assert max(xs) == pytest.approx(10)


def test_extend_ports_auto_taper_port_locations() -> None:
    """Ports land past the auto taper, at the end of the extension."""
    c0 = gf.c.straight(width=2.0, length=10)
    c = extend_ports(component=c0, cross_section="strip", length=5)

    taper = gf.get_component(
        gf.get_technology().layer_transitions[gf.get_layer("WG")],
        width1=2.0,
        width2=0.5,
    )
    ext_len = (taper.dxmax - taper.dxmin) + 5

    assert c["o1"].center == pytest.approx((-ext_len, 0))
    assert c["o2"].center == pytest.approx((10 + ext_len, 0))
    assert c["o1"].width == 0.5
    assert c.dxmin == pytest.approx(-ext_len)
    assert c.dxmax == pytest.approx(10 + ext_len)


def test_extend_ports_auto_taper_respects_port_names() -> None:
    """No taper is planted on a port that was not requested."""
    c0 = gf.c.straight(width=2.0, length=10)
    c = extend_ports(component=c0, cross_section="strip", length=5, port_names=("o1",))

    assert len(c.insts) == 3
    assert c["o2"].center == pytest.approx((10, 0))
    assert c["o2"].width == 2.0


def test_extend_ports_centered_keeps_non_extended_ports_on_instance() -> None:
    """Non-extended ports follow the centered instance, not the original cell."""
    c0 = gf.c.mmi1x2()
    c = extend_ports(component=c0, port_names=("o1",), length=5, centered=True)

    inst = next(i for i in c.insts if i.cell.name.startswith("mmi1x2"))
    for name in ("o2", "o3"):
        assert c[name].center == pytest.approx(inst.ports[name].center)


def test_line_function() -> None:
    p_start = gf.Port(name="o1", center=(0, 0), width=0.5, orientation=0, layer=1)
    p_end = gf.Port(name="o2", center=(10, 0), width=0.5, orientation=0, layer=1)
    p0, p1, p2, p3 = extension.line(p_start, p_end)
    assert p0 is not None
    assert p1 is not None
    assert p2 is not None
    assert p3 is not None


def test_line_function_coordinates() -> None:
    p0, p1, p2, p3 = extension.line((0, 0), (10, 0), width=0.5)
    assert p0 is not None
    assert p1 is not None
    assert p2 is not None
    assert p3 is not None


def test_move_polar_rad_copy_function() -> None:
    pos = (0, 0)
    angle = np.pi / 4
    length = 10
    new_pos = move_polar_rad_copy(pos, angle, length)
    assert new_pos is not None
    assert len(new_pos) == 2
