"""Materializer metadata is explicit and resolved without running geometry."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import gdsfactory as gf
import pytest


def test_properties_and_store_config(tmp_path: Path) -> None:
    gf.open_store(str(tmp_path / "properties.gdsf"))
    options = {"limits": (None, gf.expr("radius + 1")), "tags": [True, "radius"]}

    @gf.materializer(
        name="routes.properties",
        domain="optical",
        handles_junctions=False,
        bend=gf.expr("radius"),
        spacing=gf.expr("radius / 2"),
        meta={"custom": options},
    )
    def draw(c: gf.Component, spines: list[gf.Spine], radius: float = 2.5) -> None:
        raise AssertionError("metadata must not run the materializer")

    options.clear()  # The declaration owns a snapshot, not a live input.
    expected = {
        "domain": "optical",
        "handles_junctions": False,
        "bend": 2.5,
        "spacing": 1.25,
        "meta": {"custom": {"limits": [None, 3.5], "tags": [True, "radius"]}},
    }
    assert draw.properties == expected
    assert draw.materializer_name not in dict(gf._store().materializers())
    default = draw.configure()
    assert default.properties == expected
    assert default.domain == draw.domain == "optical"
    assert default.handles_junctions is draw.handles_junctions is False
    for config in (
        default.config(),
        dict(gf._store().materializers())[draw.materializer_name],
    ):
        assert config["properties"] == expected
        assert config["domain"] == "optical"
        assert config["handles_junctions"] is False
        assert json.loads(config["kind"]["function"]["params"]) == {"radius": 2.5}
    wide = draw.configure(radius=4)
    assert wide.properties["meta"] == {
        "custom": {"limits": [None, 5.0], "tags": [True, "radius"]}
    }
    assert wide.properties["bend"] == 4.0
    assert wide.properties["spacing"] == 2.0
    assert default.properties == draw.properties == expected


def test_unknown_top_level_decorator_keyword_raises() -> None:
    def draw(c: gf.Component, spines: list[gf.Spine], radius: float = 10.0) -> None:
        pass

    with pytest.raises(TypeError, match="bend_radius"):
        gf.materializer(draw, bend_radius=10)  # ty: ignore[no-matching-overload]
    with pytest.raises(TypeError, match="pitch"):
        gf.materializer(draw, pitch=5)  # ty: ignore[no-matching-overload]
    with pytest.raises(TypeError, match="meta must be a mapping"):
        gf.materializer(draw, meta=[1, 2])  # ty: ignore[no-matching-overload]


def test_no_inference_or_cell_build_on_property_access() -> None:
    @gf.cell
    def bend() -> gf.Component:
        pytest.fail("must not build the bend")

    @gf.materializer
    def draw(
        c: gf.Component,
        spines: list[gf.Spine],
        radius: float = 5.0,
        cell: object = bend,
    ) -> None:
        raise AssertionError("must not run draw")

    assert draw.properties == {}
    assert draw.configure(cell=None).properties == {}


def test_partial_overrides_recompute_only_omitted_defaults() -> None:
    @gf.materializer(spacing=gf.expr("pitch + gap"))
    def draw(
        c: gf.Component,
        spines: list[gf.Spine],
        width: float = 2.0,
        gap: float = 0.25,
        pitch: float = gf.expr("width + gap"),
        expected: float = 2.25,
    ) -> None:
        assert pitch == expected

    assert draw.properties == {"spacing": 2.5}
    configured = draw.configure(gap=1.0).configure(width=3.0)
    assert configured.properties == {"spacing": 5.0}
    assert configured.reference["params"] == {
        "width": 3.0,
        "gap": 1.0,
        "pitch": 4.0,
        "expected": 2.25,
    }
    pinned = configured.configure(pitch=4.0).configure(width=7.0)
    assert pinned.properties == {"spacing": 5.0}
    c = gf.Component()
    assert configured.place(c, [], width=4.0, expected=5.0) == []
    assert configured.place_all(c, [], gap=3.0, expected=6.0) == []
    assert configured(c, [], width=9.0, expected=10.0) == []
    assert pinned(c, [], width=9.0, expected=4.0) == []
    assert configured.properties == {"spacing": 5.0}


def test_property_declaration_changes_local_revision() -> None:
    def draw(c: gf.Component, spines: list[gf.Spine], radius: float = 1.0) -> None:
        pass

    first = gf.materializer(draw, spacing=gf.expr("radius + 1"))
    second = gf.materializer(draw, spacing=gf.expr("radius * 2"))
    assert first.properties == second.properties
    assert first.code_hash != second.code_hash


def test_invalid_properties() -> None:
    def draw(c: gf.Component, spines: list[gf.Spine], width: float = 1.0) -> None:
        pass

    with pytest.raises(ValueError, match="unknown parameter 'missing'"):
        gf.materializer(draw, meta={"rules": [gf.expr("missing + 1")]})
    with pytest.raises(ValueError, match="finite"):
        gf.materializer(draw, meta={"distance": float("inf")})
    with pytest.raises(TypeError, match="JSON"):
        gf.materializer(draw, meta={"rules": object()})
    with pytest.raises(TypeError, match="keys must be strings"):
        gf.materializer(draw, meta={1: "invalid"})  # ty: ignore[no-matching-overload]

    def mixed(
        c: gf.Component,
        spines: list[gf.Spine],
        width: Annotated[float, "um"] = 1.0,
        gap: Annotated[float, "nm"] = 300.0,
    ) -> None:
        pass

    with pytest.raises(ValueError, match="mixed units"):
        gf.materializer(mixed, spacing=gf.expr("width + gap"))

    inverse = gf.materializer(draw, width=gf.expr("1 / width"))
    with pytest.raises(ValueError, match="1 / width"):
        inverse.configure(width=0)


def test_mutable_config_is_snapshotted() -> None:
    @gf.materializer
    def draw(
        c: gf.Component, spines: list[gf.Spine], options: dict | None = None
    ) -> None:
        assert options == {"widths": [0.5, 1.0]}
        options["widths"].clear()

    widths = [0.5, 1.0]
    options = {"widths": widths}
    configured = draw.configure(options=options)
    widths.clear()
    options.clear()
    assert configured.configure().reference == configured.reference
    configured.place(gf.Component(), [])
    configured.place(gf.Component(), [])


def test_checked_placement_is_atomic_for_both_faces() -> None:
    @gf.materializer
    def draw(c: gf.Component, spines: list[gf.Spine]) -> list[gf.Spine]:
        c.add_polygon([(0, 0), (1, 0), (0, 1)], layer=(1, 0))
        return spines

    xs = gf.get_cross_section("strip")
    spine = gf.Spine([(0.0, 0.0), (1.0, 0.0)], xs, xs)
    for materializer in (draw, draw.configure()):
        c = gf.Component()
        with pytest.raises(gf.UnplacedError):
            materializer(c, [spine])
        assert not c.get_polygons_points()
        assert materializer.place(c, [spine]) == [spine]
        assert c.get_polygons_points()
