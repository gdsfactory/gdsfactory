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
