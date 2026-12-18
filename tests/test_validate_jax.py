"""Optional JAX integration: uv run --with jax pytest tests/test_validate_jax.py."""

from __future__ import annotations

from typing import Annotated

import gdsfactory as gf
import numpy as np
import pytest

jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")


@gf.validate
def sweep(wl: Annotated[jax.Array, "um", "1.2 <= . <= 1.7"]) -> jax.Array:
    return wl


def test_concrete_jax_arrays() -> None:
    for dtype in (jnp.float32, jnp.bfloat16):
        data = jnp.array([1.3, 1.5], dtype=dtype)
        assert sweep(data) is data
    with pytest.raises(ValueError, match=r"sweep.wl\[1, 0\]"):
        sweep(jnp.array([[1.5], [1.9]]))
    with pytest.raises(ValueError, match="sweep.wl"):
        sweep(jnp.array(jnp.nan))
    with pytest.raises(TypeError, match="sweep.wl"):
        sweep(np.array([1.5]))
    with pytest.raises(TypeError, match="sweep.wl"):
        sweep(jnp.array([True]))

    @gf.validate
    def even(x: Annotated[jax.Array, "% 2 == 0"]) -> jax.Array:
        return x

    with pytest.raises(ValueError, match=r"even.x\[1\]"):
        even(jnp.array([2, 3]))


def test_jit_decorator_order() -> None:
    # The first trace and a cache hit both bypass the value predicate.
    compiled = jax.jit(sweep)
    assert float(compiled(jnp.array(-1.0))) == -1.0
    assert float(compiled(jnp.array(-2.0))) == -2.0
    with pytest.raises(TypeError, match="sweep.wl"):
        compiled(jnp.array(1j))

    @gf.validate
    @jax.jit
    def checked(wl: Annotated[jax.Array, "um", "> 0"]) -> jax.Array:
        return wl * 2

    assert float(checked(jnp.array(1.5))) == 3.0
    with pytest.raises(ValueError, match="checked.wl"):
        checked(jnp.array(-1.0))


def test_scalar_tracers_and_static_arguments() -> None:
    @gf.validate
    def power(
        x: Annotated[float, "> 0"], scale: Annotated[float, "> 0"] = 1.0
    ) -> float:
        return scale * x**2

    assert float(jax.grad(power)(-2.0)) == -4.0
    np.testing.assert_allclose(jax.vmap(power)(jnp.array([-2.0, 3.0])), [4.0, 9.0])
    with pytest.raises(ValueError, match="power.scale"):
        jax.jit(lambda x: power(x, scale=-1.0))(1.0)
    with pytest.raises(TypeError, match="power.x"):
        jax.jit(power)(jnp.array([1.0]))


def test_nested_values_skip_only_traced_leaves() -> None:
    @gf.validate
    def total(groups: dict[str, list[Annotated[float | jax.Array, "> 0"]]]) -> object:
        return sum(groups["input"])

    with pytest.raises(ValueError, match=r"groups\['input'\]\[1\]"):
        jax.jit(lambda x: total({"input": [x, -1.0]}))(1.0)


def test_union_and_descriptive_only() -> None:
    @gf.validate
    def positive(x: Annotated[float | np.ndarray | jax.Array, "> 0"]) -> object:
        return x

    @gf.validate
    def numpy_only(x: Annotated[np.ndarray, "> 0"]) -> np.ndarray:
        return x

    with pytest.raises(TypeError, match="numpy_only.x"):
        numpy_only(jnp.array([1.0]))

    for value in (1.0, np.array([1.0]), jnp.array([1.0])):
        assert positive(value) is value

    def length(x: Annotated[jax.Array, "um"]) -> jax.Array:
        return x

    assert gf.validate(length) is length
