"""Uncompiled SAX example: flat reciprocal phase shift in radians."""

import jax
import jax.numpy as jnp
import sax


@jax.jit
def model(wl: float = 1.55, phase_rad: float = 0.5) -> dict[tuple[str, str], jax.Array]:
    wl = jnp.asarray(wl, dtype=float)
    transmission = jnp.exp(1j * phase_rad) + 0j * wl
    return sax.reciprocal({("o1", "o2"): transmission})
