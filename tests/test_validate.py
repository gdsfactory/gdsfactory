"""The public, opt-in scalar validation decorator."""

from __future__ import annotations

import inspect
import math
from typing import Annotated

import gdsfactory as gf
import pytest

Length = Annotated[float, "um"]
type Width = Annotated[Length, "0.2 <= . <= 0.8"]
Positive = Annotated[int, "> 0"]


def test_aliases_defaults_and_call_shape() -> None:
    calls = []

    def section(
        width: Width = 0.5,
        /,
        *,
        samples: Annotated[int, ">= 2", "% 2 == 0"] = 64,
    ) -> float:
        """Width per sample."""
        calls.append((width, samples))
        return width / samples

    checked = gf.validate(section)
    assert inspect.signature(checked) == inspect.signature(section)
    assert checked.__doc__ == section.__doc__
    assert checked() == 0.5 / 64
    assert checked(0.2, samples=2) == 0.1
    with pytest.raises(ValueError, match="section.samples = 3"):
        checked(samples=3)
    with pytest.raises(ValueError, match="section.samples"):
        checked(samples=0)
    with pytest.raises(ValueError, match="section.width"):
        checked(500)
    with pytest.raises(TypeError, match="section.samples"):
        checked(samples=True)
    with pytest.raises(ValueError, match="integer outside"):
        checked(samples=2**53 + 1)
    assert calls == [(0.5, 64), (0.2, 2)]


def test_validation_preserves_values_and_ignores_other_metadata() -> None:
    @gf.validate
    def angle(x: Annotated[float, "deg", "% 90 == 0", (0, 90)]) -> float:
        return x

    assert type(angle(180)) is int
    assert angle(-90.0) == -90.0
    for value in (91.0, math.inf, math.nan):
        with pytest.raises(ValueError, match="angle.x"):
            angle(value)
    with pytest.raises(TypeError, match="angle.x"):
        angle(False)

    def plain(x: Annotated[float, (1, 2)]) -> float:
        return x

    assert gf.validate(plain) is plain


def test_descriptive_units_and_order_independent_composition() -> None:
    def length(x: Length = math.inf) -> float:
        return x

    assert gf.validate(length) is length

    @gf.validate
    def area(x: Annotated[float, "> 0", "um", "µm"]) -> float:
        return x * x

    assert area(2) == 4
    with pytest.raises(ValueError, match="area.x"):
        area(-1)

    def mixed(x: Annotated[float, "um > 0"]) -> None:
        pass

    with pytest.raises(ValueError, match="separate strings"):
        gf.validate(mixed)


def test_factories_validate_before_lookup_and_placement() -> None:
    @gf.xsection
    def profile(width: Width = 0.5) -> gf.CrossSection:
        return gf.CrossSection(
            "profile", [((1, 0), -width / 2, width / 2)], domain="optical"
        )

    @gf.cell
    def tile(count: Annotated[int, ">= 2", "% 2 == 0"] = 2) -> gf.Component:
        c = gf.Component()
        c.add_polygon([(0, 0), (count, 0), (0, 1)], layer=(1, 0))
        return c

    @gf.materializer
    def draw(
        c: gf.Component, spines: list[gf.Spine], width: Width = 0.5
    ) -> list[gf.Spine]:
        return spines

    assert profile(0.5).width == 0.5
    assert tile().key == tile(2).key
    with pytest.raises(ValueError, match="profile.width"):
        profile(width=1.0)
    with pytest.raises(ValueError, match="tile.count"):
        tile(3)
    # Even a call canonicalizing to the existing key must be checked.
    with pytest.raises(TypeError, match="tile.count"):
        tile(2.0)  # ty: ignore[invalid-argument-type]

    c = gf.Component()
    draw.configure(width=0.4)
    assert draw(c, [], width=0.4) is c
    with pytest.raises(ValueError, match="draw.width"):
        draw.configure(width=0.9)
    with pytest.raises(ValueError, match="draw.width"):
        draw.place(c, [], width=0.9)
    with pytest.raises(ValueError, match="draw.width"):
        draw(c, [], width=0.9)


def test_factory_defaults_fail_at_declaration() -> None:
    with pytest.raises(ValueError, match="invalid.width"):

        @gf.cell
        def invalid(width: Width = 1.5) -> gf.Component:
            return gf.Component()


def test_model_registration_does_not_wrap_numerical_execution() -> None:
    def numerical(width: Width = 0.5) -> float:
        return width

    assert gf.model(numerical, engine="sax") is numerical


def test_declaration_errors() -> None:
    def bad_default(x: Annotated[float, "um", "> 0"] = 0.0) -> None:
        pass

    def typo(x: Annotated[float, "umm"]) -> None:
        pass

    def conflicting(x: Annotated[Width, "nm"]) -> None:
        pass

    def invalid(x: Annotated[int, ">="]) -> None:
        pass

    def unsupported(x: Annotated[set[float], "nm"]) -> None:
        pass

    def variadic(*values: Annotated[int, "> 0"]) -> None:
        pass

    with pytest.raises(ValueError, match="bad_default.x"):
        gf.validate(bad_default)
    with pytest.raises(ValueError, match="typo.x: unknown unit"):
        gf.validate(typo)
    with pytest.raises(ValueError, match="conflicting.x: conflicting"):
        gf.validate(conflicting)
    with pytest.raises(ValueError, match="invalid.x: invalid predicate"):
        gf.validate(invalid)
    with pytest.raises(TypeError, match="unsupported.x"):
        gf.validate(unsupported)
    with pytest.raises(TypeError, match="variadic.values"):
        gf.validate(variadic)


def test_validator_cache_keeps_each_factory_label() -> None:
    @gf.validate
    def first(x: Positive) -> int:
        return x

    @gf.validate
    def second(x: Positive) -> int:
        return x

    with pytest.raises(ValueError, match="first.x"):
        first(0)
    with pytest.raises(ValueError, match="second.x"):
        second(0)
