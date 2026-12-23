"""An origin is inspectable history, not authority for port geometry."""

from pathlib import Path

import gdsfactory as gf
import pytest


@pytest.mark.parametrize("suffix", ["gds", "oas"])
def test_producer_inspection_and_metadata_controls(tmp_path: Path, suffix: str) -> None:
    gf.open_store(str(tmp_path / "producer"))
    xs = gf.get_cross_section("strip", width=0.74)
    assert xs.reference is not None
    token = f"{xs.reference['definition']}${xs._artifact_key:016x}"
    c = gf.c.straight(cross_section=xs)
    p = c.ports[0]
    assert p.cross_section.reference is None
    assert p.cross_section_origin == token
    assert (
        gf.Component().add_port("copy", port=p, mirror=True).cross_section_origin
        == token
    )
    assert gf.Port(port=p, width=1).cross_section_origin is None
    assert (
        gf.c.straight(cross_section=p.cross_section).ports[0].cross_section_origin
        == token
    )
    file = c.write(tmp_path / f"native.{suffix}")
    restored = gf.Component.read(file).ports[0]
    assert restored.cross_section_origin == token
    session = gf._store()
    record = session.profile_origin(restored)
    assert record is not None
    assert record["call"] == xs.reference
    assert record["revision"] == xs.revision
    assert isinstance(record["context"], int)
    # A literal without history stays anonymous on both ports and in settings.
    spec = p.cross_section.to_literal()
    del spec["origin"]
    anonymous = gf.Component.read(
        gf.c.straight(cross_section=spec).write(tmp_path / f"anon.{suffix}")
    )
    assert anonymous.ports[0].cross_section_origin is None
    assert anonymous.ports[0].cross_section == p.cross_section
    naked = gf.Component.read(
        c.write(tmp_path / f"naked.{suffix}", with_metadata=False)
    )
    assert len(naked.ports) == 0
    gf.open_store(str(tmp_path / "other"))
    assert gf._store().profile_origin(restored) is None
    assert restored.width == pytest.approx(0.74)


@pytest.mark.parametrize("suffix", ["gds", "oas"])
def test_edited_port_transform_preserves_profile_and_user_info(
    tmp_path: Path, suffix: str
) -> None:
    gf.open_store(str(tmp_path / "producer"))
    xs = gf.get_cross_section("strip", width=0.74)
    c = gf.Component("sensor")
    c.add_rectangle((1, 0), 0, 0, 1, 1)
    user = {"gdsf:angle": 13.25, "gdsf:mirror": False, "gdsf:info": "user"}
    with pytest.warns(UserWarning, match="Port type test"):
        c.add_port(
            "probe",
            center=(4, -0.25),
            orientation=76.25,
            mirror=True,
            cross_section=xs,
            domain="optical",
            port_type="test",
            info=user,
        )
    path = c.write(tmp_path / f"sensor.{suffix}")
    data = path.read_bytes()
    # Edit only the KLayout transform, preserving the length of the record.
    old = b"[dcplxtrans:m38.125 *1 4,-0.25]"
    new = b"[dcplxtrans:r123.75 *1 4,-0.25]"
    assert data.count(old) == 1
    path.write_bytes(data.replace(old, new))

    gf.open_store(str(tmp_path / "reader"))
    p = gf.Component.read(path).ports["probe"]
    assert (p.angle, p.mirror) == (123.75, False)
    assert tuple(p.center) == (4, -0.25)
    assert (p.domain, p.port_type) == ("optical", "test")
    assert p.cross_section == c.ports["probe"].cross_section
    assert p.cross_section_origin == c.ports["probe"].cross_section_origin
    assert all(p.info[key] == value for key, value in user.items())
    # The user's fields occur exactly once, inside gdsf:info.
    assert data.count(b"'gdsf:angle'") == data.count(b"'gdsf:mirror'") == 1
    assert b"gdsf:reference" not in data


@gf.xsection
def asymmetric_profile() -> gf.CrossSection:
    return gf.CrossSection(
        "stack",
        [((2, 1), 1, 2), ((7, 0), -0.3, 0.3)],
        core_bands=[1],
        domain="optical",
        radius_min=8,
        simplify=[(0, 0.002)],
    )


@pytest.mark.parametrize("mirror", [False, True])
def test_straight_from_magnified_port_meets_every_band(mirror: bool) -> None:
    from shapely.geometry import Polygon, box

    xs = asymmetric_profile()
    child = gf.c.straight(length=10, cross_section=xs)
    c = gf.Component()
    ref = c.add_ref(child, mag=2, reflection=mirror)
    p = ref["o2"]
    assert p.center == (20, 0)
    assert p.mirror == mirror
    assert p.width == pytest.approx(1.2)
    assert p.cross_section.bands() == [((2, 1), 2, 4), ((7, 0), -0.6, 0.6)]
    assert p.cross_section.core_bands == [1]
    assert p.cross_section.radius_min == xs.radius_min
    assert p.cross_section.simplify == xs.simplify
    assert p.cross_section.domain == xs.domain
    assert p.cross_section_origin is None
    assert child.ports["o2"].cross_section == xs
    assert child.ports["o2"].cross_section_origin

    other = c << gf.c.straight(length=7, cross_section=p.cross_section)
    other.connect("o1", p, mirror=p.mirror)
    polygons = c.get_polygons(merge=True)
    (core,) = polygons[(7, 0)]
    (side,) = polygons[(2, 1)]
    assert Polygon(core).equals(box(0, -0.6, 27, 0.6))
    lo, hi = (2, 4) if mirror else (-4, -2)
    assert Polygon(side).equals(box(0, lo, 27, hi))


def test_magnified_array_element_matches_the_expanded_ports() -> None:
    c = gf.Component()
    ref = c.add_ref(
        gf.c.straight(length=10, cross_section=asymmetric_profile()),
        mag=2,
        angle=90,
        reflection=True,
        columns=3,
        rows=2,
        column_pitch=20,
        row_pitch=30,
    )
    p = ref.ports["o2", 2, 1]
    assert p.center == (60, 100)
    assert p.orientation == 90
    assert p.mirror
    assert p.cross_section.bands() == [((2, 1), 2, 4), ((7, 0), -0.6, 0.6)]
    assert len(ref.ports) == 12
    assert all(q.cross_section == p.cross_section for q in ref.ports)


def test_magnification_rounds_each_signed_edge_once() -> None:
    xs = gf.CrossSection("offset", [((7, 0), -0.251, 0.25)], domain="optical")
    c = gf.Component()
    child = gf.c.straight(length=10, cross_section=xs)
    p = c.add_ref(child, mag=1.5)["o2"]
    assert p.cross_section.bands() == [((7, 0), -0.377, 0.375)]
    assert p.width == pytest.approx(0.752)


def test_unit_magnification_keeps_the_profile_origin() -> None:
    child = gf.c.straight(length=10, cross_section=asymmetric_profile())
    ref = gf.Component().add_ref(child, angle=90, reflection=True)
    assert ref["o2"].cross_section_origin == child.ports["o2"].cross_section_origin
    assert ref["o2"].cross_section == child.ports["o2"].cross_section


def test_magnified_port_rejects_an_unrepresentable_width() -> None:
    child = gf.c.straight(length=0.1, width=1)
    ref = gf.Component().add_ref(child, mag=4_000_000)
    with pytest.raises(ValueError, match="scaled profile"):
        _ = ref.ports
    assert child.ports["o2"].width == 1


@pytest.mark.parametrize("suffix", ["gds", "oas"])
@pytest.mark.parametrize("mirror", [False, True])
def test_complete_port_interface_survives_transform_edit(
    tmp_path: Path, suffix: str, mirror: bool
) -> None:
    """Standard pose fields do not replace the richer native interface."""
    gf.open_store(str(tmp_path / "producer"))
    xs = asymmetric_profile()
    user = {
        "gdsf:angle": 13.25,
        "gdsf:mirror": not mirror,
        "gdsf:xs": "user profile",
        "gdsf:origin": "user origin",
        "gdsf:exact": [1, 2],
        "gdsf:domain": "user domain",
        "gdsf:info": {"nested": True},
    }
    c = gf.Component("stacked_sensor")
    c.add_rectangle((7, 0), 0, 0, 1, 1)
    with pytest.warns(UserWarning, match="Port type test"):
        original = c.add_port(
            "probe",
            center=(4.0004, -0.2504),
            orientation=76.25,
            mirror=mirror,
            cross_section=xs,
            domain="electrical",
            port_type="test",
            info=user,
        )
    with pytest.warns(UserWarning, match="foreign rectangle"):
        path = c.write(tmp_path / f"stacked_sensor.{suffix}")
    data = path.read_bytes()
    pose = b"m38.125" if mirror else b"r76.25"
    edited_pose = b"r123.75" if mirror else b"m61.25"
    old = b"[dcplxtrans:" + pose + b" *1 4,-0.25]"
    new = b"[dcplxtrans:" + edited_pose + b" *1 4,-0.25]"
    assert len(old) == len(new) and data.count(old) == 1

    gf.open_store(str(tmp_path / "reader"))
    for edited in (False, True):
        path.write_bytes(data.replace(old, new) if edited else data)
        p = gf.Component.read(path).ports["probe"]
        expected_angle = (123.75 if mirror else 122.5) if edited else 76.25
        assert (p.angle, p.mirror) == (expected_angle, not mirror if edited else mirror)
        assert p.center == original.center
        assert p.cross_section == original.cross_section
        assert p.cross_section.bands() == xs.bands()
        assert p.cross_section.core_bands == [1]
        assert p.cross_section.radius_min == 8
        assert p.cross_section.simplify == [(0, 0.002)]
        assert p.cross_section.domain == "optical"
        assert (p.domain, p.port_type) == ("electrical", "test")
        assert p.cross_section_name == original.cross_section_name
        assert p.cross_section_origin == original.cross_section_origin is not None
        assert gf._store().profile_origin(p) is None
        assert all(p.info[key] == value for key, value in user.items())


def test_forged_and_corrupt_metadata(tmp_path: Path) -> None:
    gf.open_store(str(tmp_path / "store"))
    c = gf.c.straight()
    origin = c.ports[0].cross_section_origin
    alternate = gf.Port(
        cross_section=gf.get_cross_section("strip", width=0.7)
    ).cross_section_origin
    assert origin is not None and alternate is not None
    token, other = origin.encode(), alternate.encode()
    path = c.write(tmp_path / "straight.gds")
    data = path.read_bytes()
    assert token in data and len(token) == len(other) and token != other
    assert b"gdsf:reference" not in data and b"gdsf:profile" not in data
    path.write_bytes(data.replace(token, other))
    p = gf.Component.read(path).ports[0]
    assert p.width == 0.5
    with pytest.raises(ValueError, match="does not match"):
        gf._store().profile_origin(p)
    path.write_bytes(data.replace(token, b"!" * len(token)))
    with pytest.warns(UserWarning, match="invalid port origin"):
        p = gf.Component.read(path).ports[0]
    assert p.width == 0.5 and p.cross_section_origin is None
    # The valid foreign declaration must not mask corrupt native geometry.
    marker = b"gdsf:xs'=>'1:"
    assert marker in data
    path.write_bytes(data.replace(marker, marker[:-2] + b"9:"))
    with pytest.raises(ValueError, match="port"):
        gf.Component.read(path)
    with pytest.warns(UserWarning, match="geometry only"):
        geometry = gf.Component.read(path, with_metadata=False)
    assert geometry.xsize == c.xsize and not len(geometry.ports)


def test_export_rejection_does_not_truncate(tmp_path: Path) -> None:
    c = gf.Component()
    c.add_port(
        "p",
        cross_section=gf.CrossSection("odd", [((1, 0), -0.25, 0.251)]),
        center=(0, 0),
        orientation=0,
        info={"note": "λ" * 20000},
    )
    path = tmp_path / "existing.gds"
    path.write_bytes(b"original")
    with pytest.raises(ValueError, match="foreign rectangle"):
        c.write(path, strict_foreign=True)
    with (
        pytest.warns(UserWarning, match="foreign rectangle"),
        pytest.raises(Exception, match="record limit"),
    ):
        c.write(path)
    assert path.read_bytes() == b"original"


def test_copied_aperture_edits_keep_other_bands() -> None:
    xs = gf.CrossSection(
        "aux",
        [((4, 0), 1, 2), ((7, 1), -0.2, 0.4)],
        [1],
        radius_min=8,
        domain="optical",
    )
    p = gf.Port(cross_section=xs)
    for edited in (
        gf.Port(port=p, width=0.501, layer=(2, 1)),
        gf.Component().add_port("q", port=p, width=0.501, layer=(2, 1)),
    ):
        assert edited.cross_section.bands()[0] == xs.bands()[0]
        assert edited.cross_section.core == ((2, 1), -0.151, 0.351)
        assert edited.layer == (2, 1)
        assert edited.cross_section.radius_min == 8
    both = gf.CrossSection("pair", xs.bands(), [0, 1], domain="optical")
    with pytest.raises(ValueError, match="multiple core bands"):
        gf.Port(port=gf.Port(cross_section=both), width=0.3)


def test_domains_and_datatypes_use_independent_overrides() -> None:
    child = gf.Component()
    child.add_port("e", width=0.5, layer=(4, 0), domain="electrical", center=(0, 0))
    top = gf.Component()
    ref = top << child
    other = gf.Port(width=0.5, layer=(4, 1), domain="optical")
    with pytest.raises(ValueError, match="domains differ"):
        ref.connect("e", other, allow_layer_mismatch=True)
    with pytest.raises(ValueError, match="layers differ"):
        ref.connect("e", other, allow_type_mismatch=True)
    ref.connect("e", other, allow_layer_mismatch=True, allow_type_mismatch=True)
