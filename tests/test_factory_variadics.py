"""A factory cannot consume inputs missing from its declared parameters."""

from pathlib import Path

import gdsfactory as gf
import pytest


def test_unbounded_keywords_fail_at_declaration(tmp_path: Path) -> None:
    gf.open_store(str(tmp_path / "store"))

    with pytest.raises(TypeError, match=r"track.*\*\*options.*explicit"):

        @gf.cell
        def track(**options) -> gf.Component:  # noqa: ANN003
            return gf.c.straight(width=options.get("width", 1.0))


def test_variadic_positionals_fail_at_declaration(tmp_path: Path) -> None:
    gf.open_store(str(tmp_path / "store"))

    with pytest.raises(TypeError, match=r"profile.*\*widths.*explicit"):

        @gf.xsection
        def profile(*widths: float) -> gf.CrossSection:
            return gf.cross_section.strip(width=sum(widths))


def test_variadic_materializer_config_fails_at_declaration(tmp_path: Path) -> None:
    gf.open_store(str(tmp_path / "store"))

    with pytest.raises(TypeError, match=r"draw.*\*\*config.*explicit"):

        @gf.materializer
        def draw(c: gf.Component, spines: list[gf.Spine], **config) -> None:  # noqa: ANN003
            pass


def test_annotated_keywords_cannot_bypass_the_cache_key(tmp_path: Path) -> None:
    gf.open_store(str(tmp_path / "store"))

    @gf.cell
    def path(length: float = 7.0, **options: float) -> gf.Component:
        return gf.c.straight(length=length, width=options.get("width", 0.5))

    assert path().xsize == 7.0
    with pytest.raises(TypeError, match="width"):
        path(width=2.0)
    with pytest.raises(TypeError, match="width"):
        path(length=8.0, width=2.0)
