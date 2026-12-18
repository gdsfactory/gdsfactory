"""The public, opt-in scalar validation decorator."""

from __future__ import annotations

import inspect
import math
from typing import Annotated

import gdsfactory as gf
import pytest

Length = Annotated[float, "um"]
type Width = Annotated[Length, "0.2 <= . <= 0.8"]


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
    def angle(x: Annotated[float, "deg", "% 90 == 0", gf.Range(0, 90)]) -> float:
        return x

    assert type(angle(180)) is int
    assert angle(-90.0) == -90.0
    for value in (91.0, math.inf, math.nan):
        with pytest.raises(ValueError, match="angle.x"):
            angle(value)
    with pytest.raises(TypeError, match="angle.x"):
        angle(False)

    def plain(x: Annotated[float, gf.Range(1, 2)]) -> float:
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


def test_declaration_errors() -> None:
    def bad_default(x: Annotated[float, "um", "> 0"] = 0.0) -> None:
        pass

    def typo(x: Annotated[float, "umm"]) -> None:
        pass

    def conflicting(x: Annotated[Width, "nm"]) -> None:
        pass

    def invalid(x: Annotated[int, ">="]) -> None:
        pass

    def unsupported(x: Annotated[list[float], "nm"]) -> None:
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
