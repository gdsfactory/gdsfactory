"""Nested parameter checks for functions and stored factories."""

from __future__ import annotations

from collections import UserDict
from collections.abc import Mapping, Sequence
from typing import Annotated

import gdsfactory as gf
import numpy as np
import pytest

Width = Annotated[float, "um", "0.2 <= . <= 0.8"]
Angle = Annotated[float, "deg", "% 90 == 0"]
type Profiles = dict[str, list[Width]]


def test_nested_aliases_and_paths() -> None:
    @gf.validate
    def profiles(widths: Profiles) -> Profiles:
        return widths

    widths = {"input": [0.5], "output": [0.3, 0.8]}
    assert profiles(widths) is widths
    assert profiles({"input": []}) == {"input": []}
    widths["output"][1] = 1.0
    with pytest.raises(ValueError, match=r"profiles.widths\['output'\]\[1\] = 1.0"):
        profiles(widths)


def test_outer_metadata_and_mapping_values() -> None:
    @gf.validate
    def total(values: Annotated[Mapping[int, Sequence[float]], "um", "> 0"]) -> float:
        return sum(sum(group) for group in values.values())

    assert total(UserDict({-1: (0.5, 0.6), 0: [0.1]})) == pytest.approx(1.2)
    with pytest.raises(ValueError, match=r"values\[-1\]\[1\]"):
        total({-1: [0.4, -0.1]})
    for text in ("", "12"):
        with pytest.raises(TypeError, match=r"values\[0\]"):
            total({0: text})  # ty: ignore[invalid-argument-type]
    stream = iter([0.4, 0.5])
    with pytest.raises(TypeError, match="Sequence"):
        total({0: stream})  # ty: ignore[invalid-argument-type]
    assert next(stream) == 0.4


def test_fixed_and_variable_tuples() -> None:
    @gf.validate
    def section(spec: tuple[Width, Angle, str], gaps: tuple[Width, ...] = ()) -> str:
        return spec[2]

    assert section((0.5, 90, "strip"), (0.2, 0.3)) == "strip"
    with pytest.raises(ValueError, match=r"spec\[1\].*deg"):
        section((0.4, 45, "strip"))
    with pytest.raises(ValueError, match=r"gaps\[1\]"):
        section((0.4, 90, "strip"), (0.5, 0.9))
    with pytest.raises(ValueError, match="expected 3 elements"):
        section((0.4, 90))  # ty: ignore[invalid-argument-type]


def test_outer_and_inner_constraints_compose() -> None:
    @gf.validate
    def narrow(values: Annotated[list[Width], "< 0.6"]) -> None:
        pass

    narrow([0.2, 0.5])
    for bad in (0.1, 0.7):
        with pytest.raises(ValueError, match=r"values\[0\]"):
            narrow([bad])

    def invalid(values: Annotated[list[Width], "nm"]) -> None:
        pass

    with pytest.raises(ValueError, match="conflicting"):
        gf.validate(invalid)

    def descriptive(values: Annotated[list[float], "um"]) -> None:
        pass

    assert gf.validate(descriptive) is descriptive


def test_mutable_defaults_and_nested_arrays() -> None:
    default = {"wl": np.array([1.5, 1.6])}

    @gf.validate
    def sweeps(data: dict[str, Annotated[np.ndarray, "um", "> 0"]] = default) -> object:
        return data

    assert sweeps() is default
    default["wl"][1] = 0
    with pytest.raises(ValueError, match=r"data\['wl'\]\[1\]"):
        sweeps()


def test_invalid_nested_default_rejected_at_decoration() -> None:
    with pytest.raises(ValueError, match=r"invalid.widths\[1\]"):

        @gf.cell
        def invalid(widths: tuple[Width, ...] = (0.4, 1.0)) -> gf.Component:
            return gf.Component()


def test_factory_sequence_and_map() -> None:
    @gf.cell
    def pair(widths: tuple[Width, Width] = (0.4, 0.5)) -> gf.Component:
        return gf.Component()

    assert pair().key == pair((0.4, 0.5)).key
    assert pair().key == pair([0.4, 0.5]).key  # ty: ignore[invalid-argument-type]
    with pytest.raises(ValueError, match=r"pair.widths\[1\]"):
        pair((0.4, 1.0))

    @gf.xsection
    def profile(
        widths: Annotated[dict[str, float], "um", "> 0"] = {"wg": 0.5},
    ) -> gf.CrossSection:
        half = widths["wg"] / 2
        return gf.CrossSection("profile", [((1, 0), -half, half)], domain="optical")

    assert profile().width == 0.5
    with pytest.raises(ValueError, match=r"profile.widths\['wg'\]"):
        profile({"wg": -1.0})

    @gf.materializer
    def draw(
        c: gf.Component, spines: list[gf.Spine], widths: tuple[Width, ...] = (0.5,)
    ) -> list[gf.Spine]:
        return spines

    draw.configure(widths=(0.5,))
    with pytest.raises(ValueError, match=r"draw.widths\[0\]"):
        draw.configure(widths=(1.5,))
    with pytest.raises(ValueError, match=r"draw.widths\[0\]"):
        draw.place(gf.Component(), [], widths=(1.5,))
