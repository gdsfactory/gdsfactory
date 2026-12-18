"""Formula defaults are overridden, resolved and then validated."""

from __future__ import annotations

import inspect
import math
from typing import Annotated

import gdsfactory as gf
import pytest

Length = Annotated[float, "um", "> 0"]


def test_forward_references_overrides_and_required_inputs() -> None:
    @gf.validate
    def dimensions(
        width: Length,
        /,
        *,
        span: Length = gf.expr("2 * pitch"),
        pitch: Length = gf.expr("width + gap"),
        gap: Length = 0.25,
    ) -> tuple[float, float]:
        return pitch, span

    assert dimensions(0.5) == (0.75, 1.5)
    assert dimensions(0.5, gap=0.5) == (1.0, 2.0)
    assert dimensions(0.5, pitch=1.25) == (1.25, 2.5)
    assert dimensions(0.5, span=1.0) == (0.75, 1.0)
    assert "gf.expr('width + gap')" in str(inspect.signature(dimensions))
    with pytest.raises(ValueError, match="dimensions.span"):
        dimensions(0.5, pitch=0.0)
    with pytest.raises(ValueError, match="dimensions.pitch"):
        dimensions(0.5, pitch=0.0, span=1.0)


def test_cell_cache_and_validation() -> None:
    @gf.cell
    def pair(
        width: Length = 0.5, gap: Length = 0.25, pitch: Length = gf.expr("width + gap")
    ) -> gf.Component:
        c = gf.Component()
        c.add_polygon([(0, 0), (pitch, 0), (0, width)], layer=(1, 0))
        return c

    assert vars(pair)["_gdsf_param_specs"][-1] == ("pitch", "float", True, 0.75)
    assert pair().key == pair(pitch=0.75).key
    assert pair(width=0.75).key == pair(0.75, 0.25, 1.0).key
    assert pair(width=0.75).key != pair().key
    with pytest.raises(ValueError, match="pair.pitch"):
        pair(pitch=-1)


def test_profile_and_materializer() -> None:
    @gf.xsection
    def profile(
        width: Length = 0.5, half: Length = gf.expr("width/2")
    ) -> gf.CrossSection:
        return gf.CrossSection("profile", [((1, 0), -half, half)], domain="optical")

    assert profile(width=0.8).width == pytest.approx(0.8)
    assert profile(half=0.3).width == pytest.approx(0.6)

    @gf.materializer
    def draw(
        c: gf.Component,
        spines: list[gf.Spine],
        n: int = 2,
        size: int = gf.expr("n * 2"),
    ) -> list[gf.Spine]:
        assert type(size) is int and size == 2 * n
        return spines

    draw(gf.Component(), [], n=3)
    draw.configure(n=4).place(gf.Component(), [])


def test_numeric_results_and_overridden_division() -> None:
    @gf.validate
    def ratio(n: int = 2, count: int = gf.expr("4 / n")) -> int:
        return count

    assert ratio() == 2
    assert ratio(n=0, count=3) == 3
    with pytest.raises(ValueError, match="ratio.count"):
        ratio(n=0)
    with pytest.raises(ValueError, match="exact integer"):
        ratio(n=3)

    @gf.validate
    def perimeter(
        radius: Length = 2.0, length: Length = gf.expr("2 * pi * radius")
    ) -> float:
        return length

    assert perimeter() == 4 * math.pi


def test_bad_declarations() -> None:
    def cycle(a: float = gf.expr("b"), b: float = gf.expr("a")) -> None:
        pass

    def unknown(a: float = gf.expr("missing + 1")) -> None:
        pass

    def mixed(
        width: Length = 0.5, gap: Annotated[float, "nm"] = gf.expr("width / 2")
    ) -> None:
        pass

    def invalid(a: Length = 1.0, b: Length = gf.expr("a - 2")) -> None:
        pass

    def unsafe(a: float = gf.expr("abs(-1)")) -> None:
        pass

    with pytest.raises(ValueError, match="circular"):
        gf.validate(cycle)
    with pytest.raises(ValueError, match="unknown parameter 'missing'"):
        gf.validate(unknown)
    with pytest.raises(ValueError, match="mixed units"):
        gf.validate(mixed)
    with pytest.raises(ValueError, match="invalid.b"):
        gf.validate(invalid)
    with pytest.raises(ValueError, match="invalid expression"):
        gf.validate(unsafe)
