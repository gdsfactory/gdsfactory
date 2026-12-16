"""Reusable authoring specs, frozen values and terminal overrides."""

import inspect
import json
from pathlib import Path

import gdsfactory as gf
import pytest


def literal() -> dict[str, object]:
    return {
        "kind": "literal",
        "dbu_m": 1e-9,
        "bands": [[2, 1, 1000, 2000], [7, 0, -300, 300]],
        "core_bands": [1],
        "radius_min": 8000,
        "domain": "Optical",
        "simplify": [],
        "label": "tracks.stack",
    }


def test_literal_everywhere() -> None:
    spec = literal()
    xs = gf.get_cross_section(spec)
    assert xs.reference is None
    assert xs.to_literal() == spec
    assert gf.Port(cross_section=spec).width == 0.6
    assert gf.Port(cross_section="strip").width == gf.get_cross_section("strip").width
    assert gf.Port(
        cross_section={"cross_section": "strip", "settings": {"width": 0.7}}
    ).width == pytest.approx(0.7)
    assert (
        gf.Component().add_port("o", center=(0, 0), cross_section=spec).domain
        == "optical"
    )
    # Here the wrapper resolves the spec before both lookup and execution.
    trace = gf.c.straight(cross_section=spec)
    assert trace["o1"].cross_section == xs
    assert trace.key == gf.c.straight(cross_section=xs).key
    assert (
        gf.path.extrude(gf.path.straight(), cross_section=spec)["o2"].cross_section
        == xs
    )
    assert gf._gdsf.rehydrate({"values": [spec]})["values"][0] == xs
    with pytest.raises(ValueError, match="grid"):
        gf.get_cross_section(dict(spec, dbu_m=1e-8))
    with pytest.raises(ValueError, match="domain"):
        gf.Port(cross_section=xs, port_type="optical", domain="electrical")


@pytest.mark.parametrize("dictionary_first", [True, False])
def test_literal_map_and_frozen_object_keep_distinct_geometry(
    tmp_path: Path, dictionary_first: bool
) -> None:
    gf.open_store(str(tmp_path / "cache"))

    @gf.cell
    def draw(settings: dict) -> gf.Component:
        c = gf.Component()
        width = 3 if isinstance(settings["value"], dict) else 12
        c.add_rectangle((1, 0), 0, 0, width, 1)
        return c

    xs = gf.get_cross_section("strip", width=0.7).freeze()
    data = xs.to_literal()
    cases = [(data, 3), (xs, 12)]
    if not dictionary_first:
        cases.reverse()
    keys = set()
    for value, expected in cases + cases[::-1]:
        result = draw({"value": value})
        assert result.dxsize == expected
        keys.add(result.key)
        recorded = result.reference
        assert recorded is not None
        assert gf._rehydrate(recorded).dxsize == expected
    assert len(keys) == 2
    settings = draw({"value": data}).settings["settings"]
    assert json.loads(json.dumps(settings)) == {"value": data}


def test_profile_shaped_user_data_is_not_validated_as_a_profile() -> None:
    @gf.xsection
    def measure(settings: dict | None = None) -> gf.CrossSection:
        return gf.rect((1, 0), len(settings["bands"]) if settings else 1)

    data = {"kind": "literal", "bands": ["red", "blue"]}
    result = measure(settings=data)
    assert result.width == 2
    assert gf._rehydrate(result.reference).width == 2


def test_freeze_and_artifact_identity(tmp_path: Path) -> None:
    gf.open_store(str(tmp_path / "cache"))
    live = gf.get_cross_section("strip", width=0.7)
    frozen = live.freeze()
    assert frozen.reference is None and live.reference is not None
    exported = frozen.to_literal()
    anonymous = gf.get_cross_section(
        {k: v for k, v in exported.items() if k != "origin"}
    )
    assert frozen == anonymous
    a = gf.c.straight(cross_section=frozen)
    b = gf.c.straight(cross_section=anonymous)
    assert a.key != b.key
    for xs, expected in [(anonymous, None), (frozen, exported["origin"])]:
        hit = gf.c.straight(cross_section=xs)
        assert hit["o1"].cross_section_origin == expected
        assert hit["o1"].cross_section.to_literal().get("origin") == expected
    assert "with_provenance" not in inspect.signature(a.write).parameters


@pytest.mark.parametrize("suffix", ["gds", "oas"])
def test_history_in_settings_and_ports(tmp_path: Path, suffix: str) -> None:
    gf.open_store(str(tmp_path / "cache"))
    x = gf.get_cross_section("strip", width=0.7).freeze()
    raw = x.to_literal()
    token = raw.pop("origin")
    variants = [
        (None, raw),
        (token, x),
        (
            "tracks.other$0000000000000001",
            dict(raw, origin="tracks.other$0000000000000001"),
        ),
    ]
    for length, order in [(5, variants), (6, list(reversed(variants)))]:
        keys = set()
        for origin, spec in order + order[::-1]:
            trace = gf.c.straight(length=length, cross_section=spec)
            keys.add(trace.key)
            assert trace["o1"].cross_section_origin == origin
        assert len(keys) == 3
    trace = gf.c.straight(length=5, cross_section=x)
    full = trace.write(tmp_path / f"full.{suffix}")
    assert full.read_bytes().count(token.encode()) >= 3  # two ends and settings
    assert gf.Component.read(full)["o1"].cross_section_origin == token
    geometry = trace.write(tmp_path / f"geometry.{suffix}", with_metadata=False)
    assert token.encode() not in geometry.read_bytes()
    assert not len(gf.Component.read(geometry).ports)


def test_terminal_factory_and_literal(tmp_path: Path) -> None:
    gf.open_store(str(tmp_path / "cache"))
    live = gf.get_cross_section("strip", width=0.65)
    recipe = live.reference
    assert recipe is not None
    file = tmp_path / "probe.json"
    doc = {
        "gdsf": "circuit",
        "schema_version": 1,
        "interface": [
            {
                "name": "a",
                "cross_section": recipe,
                "layout": {"position": [0, 0]},
                "domain": "Electrical",
                "mirror": True,
                "info": {"port_type": "test"},
            },
            {
                "name": "b",
                "cross_section": literal(),
                "layout": {"position": [0, 1000]},
            },
        ],
    }
    file.write_text(json.dumps(doc))
    c = gf._store().compose_circuit(str(tmp_path), "probe")
    p = c["a"]
    assert (p.width, p.domain, p.mirror, p.port_type) == (
        0.65,
        "electrical",
        True,
        "test",
    )
    assert p.cross_section_origin == live.to_literal()["origin"]
    assert c["b"].width == 0.6
    assert c.get_circuit()["interface"][0]["cross_section"] == recipe
    file.write_text(file.read_text().replace(recipe["definition"], "missing.factory"))
    with pytest.raises(ValueError, match="unknown cross-section"):
        gf._store().compose_circuit(str(tmp_path), "probe")


def test_anonymous_arguments_retain_metadata(tmp_path: Path) -> None:
    gf.open_store(str(tmp_path / "cache"))
    live = gf.get_cross_section("strip")
    spec = live.to_literal()
    token = spec.pop("origin")
    names = []
    for xs, kind in [(live, "test"), (spec, "test"), (spec, "other")]:
        child = gf.Component()
        child.add_port("o", center=(0, 0), cross_section=xs, port_type=kind)
        names.append(gf._store().remember_cell(child))
    assert len(set(names)) == 3
    for name, origin, kind in zip(
        names, [token, None, None], ["test", "test", "other"], strict=True
    ):
        stored = gf._store().load_component(name)
        assert stored is not None
        port = stored["o"]
        assert (port.cross_section_origin, port.port_type) == (origin, kind)
