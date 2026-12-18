"""Elementwise predicates for ordinary NumPy functions, not stored factories."""

from __future__ import annotations

from typing import Annotated

import gdsfactory as gf
import numpy as np
import numpy.typing as npt
import pytest

Wavelengths = Annotated[float | npt.NDArray[np.float64], "um", "1.2 <= . <= 1.7"]


@gf.validate
def sweep(wl: Wavelengths) -> float | npt.NDArray[np.float64]:
    return wl


@gf.validate
def even(values: Annotated[np.ndarray, ">= 2", "% 2 == 0"]) -> np.ndarray:
    return values


def test_union_and_numpy_scalars() -> None:
    assert sweep(1.55) == 1.55
    wl = np.linspace(1.2, 1.7, 51)
    assert sweep(wl=wl) is wl
    scalar = np.float64(1.5)
    assert sweep(scalar) is scalar
    with pytest.raises(ValueError, match="sweep.wl"):
        sweep(1.9)
    with pytest.raises(TypeError, match="float32"):
        sweep(wl.astype(np.float32))  # ty: ignore[invalid-argument-type]

    @gf.validate
    def count(n: Annotated[np.int64, "% 2 == 0"]) -> np.int64:
        return n

    n = np.int64(2)
    assert count(n) is n
    with pytest.raises(ValueError, match="count.n"):
        count(np.int64(3))
    with pytest.raises(ValueError, match="integer outside"):
        count(np.int64(2**53 + 1))


def test_first_failure_in_logical_order() -> None:
    # Transpose and reverse: storage order is not logical index order.
    wl = np.array([[1.55, 1.9], [1.8, 1.4], [1.3, 1.5]]).T[:, ::-1]
    wl.flags.writeable = False
    with pytest.raises(ValueError, match=r"sweep.wl\[0, 1\] = 1.8: expected um"):
        sweep(wl)
    for bad in (np.nan, np.inf, -np.inf):
        with pytest.raises(ValueError, match=r"sweep.wl\[1\]"):
            sweep(np.array([1.55, bad]))


def test_shape_dtype_and_precision() -> None:
    for values in (
        np.array(2),
        np.empty((2, 0)),
        np.array([2, 4], dtype=np.uint32),
        np.array([2, 4], dtype=np.float32),
        np.broadcast_to(np.float64(4), (3, 2)),
    ):
        assert even(values) is values
    for bad in (np.array(1), np.array([0, 2]), np.array([2, 3])):
        with pytest.raises(ValueError, match="even.values"):
            even(bad)
    for large in (np.array([-(2**53) - 1]), np.array([2**63], dtype=np.uint64)):
        with pytest.raises(ValueError, match="integer outside"):
            even(large)
    for unsupported in (
        np.array([True]),
        np.array([2j]),
        np.array([2], dtype=object),
        np.ma.array([2, 3], mask=[False, True]),
    ):
        with pytest.raises(TypeError, match="even.values"):
            even(unsupported)


def test_no_implicit_conversion_or_shape_coercion() -> None:
    class Tracer:
        def __array__(self) -> np.ndarray:
            raise AssertionError("validation must not materialize a device array")

    with pytest.raises(TypeError, match="even.values"):
        even(Tracer())  # ty: ignore[invalid-argument-type]
    with pytest.raises(TypeError, match="even.values"):
        even(2)  # ty: ignore[invalid-argument-type]
    with pytest.raises(TypeError, match="even.values"):
        even([2, 4])  # ty: ignore[invalid-argument-type]

    # A byte offset need not satisfy Rust's alignment requirements.
    unaligned = np.ndarray((2,), dtype=np.float64, buffer=bytearray(17), offset=1)
    unaligned[:] = [2, 4]
    assert even(unaligned) is unaligned


def test_mutable_defaults_and_unit_only_metadata() -> None:
    default = np.array([2.0])

    @gf.validate
    def positive(values: Annotated[npt.NDArray, "> 0"] = default) -> np.ndarray:
        return values

    assert positive() is default
    default[0] = 0
    with pytest.raises(ValueError, match=r"positive.values\[0\]"):
        positive()

    def descriptive(values: Annotated[np.ndarray, "um"]) -> np.ndarray:
        return values

    assert gf.validate(descriptive) is descriptive
