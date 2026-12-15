"""Uncompiled SAX example: flat reciprocal phase shift in radians."""

import jax
import jax.numpy as jnp
import sax


@jax.jit
def model(wl=1.55, phase_rad=0.5):
    wl = jnp.asarray(wl, dtype=float)
    transmission = jnp.exp(1j * phase_rad) + 0j * wl
    return sax.reciprocal({("o1", "o2"): transmission})
